/*
 * TinyBNN - a hard-wired binarised neural network for Tiny Tapeout.
 *
 * Copyright (c) 2026 GraffiT1
 * SPDX-License-Identifier: Apache-2.0
 *
 * A two-layer network whose weights are constants in the logic (no weight memory):
 *
 * - input: an 8x8 image with 2 bits per pixel, sent as 16 bytes
 * - hidden layer: 16 neurons with binary (+1 / -1) weights, computed one pixel per clock
 *   in a three-stage pipeline (weight ROM, accumulate, threshold)
 * - output layer: int4 weights over the 16 hidden bits, argmax, 7-segment output
 *
 * On its own it recognises a handwritten digit without any weights from the host.
 *
 * Together with TinyNPU Lite it is that chip's front end: in link mode it streams
 * its 16 hidden features, in TinyNPU Lite's byte protocol, straight into TinyNPU
 * Lite's activation buffer, and TinyNPU Lite computes a programmable output layer
 * from them. TinyBNN also forwards host bytes to TinyNPU Lite and passes on its
 * BUSY, so one host drives both chips. See docs/info.md.
 */

`default_nettype none

module tt_um_graffit1_tinybnn (
    input  wire [7:0] ui_in,    // Dedicated inputs
    output wire [7:0] uo_out,   // Dedicated outputs
    input  wire [7:0] uio_in,   // IOs: Input path
    output wire [7:0] uio_out,  // IOs: Output path
    output wire [7:0] uio_oe,   // IOs: Enable path (active high: 0=input, 1=output)
    input  wire       ena,      // always 1 when the design is powered, so you can ignore it
    input  wire       clk,      // clock
    input  wire       rst_n     // reset_n - low to reset
);

  // ------------------------------------------------------------------
  // Hard-wired network (written by tools/train_bnn.py)
  // ------------------------------------------------------------------
  // W1[64*j + i]   weight of pixel i in hidden neuron j: 1 = +1, 0 = -1
  // TH[8*j +: 8]   threshold of hidden neuron j
  // W2[4*(16*k + j) +: 4]  int4 weight of hidden bit j in output k
  // CB[6*k +: 6]   int6 bias of output k
  // GENERATED BEGIN (do not edit by hand)
  localparam [1023:0] W1 = 1024'hFEF2001093935BFF819A1E6262F0B2897E7F42C163F3370E1F24E58183637F388C9110F59E9B99E5F1B61F0B7CFEA1001F7D75E60685CBF60D47E008BD67EF5F848B9A7370709BD10602326EFF864ED7FABC1F8F068E8D04F8B20188B97F773DE4ED1C199151FFF8F67E7E9B101042A3106CFEC76FEF01009961F17D9F792011;
  localparam [127:0]  TH = 128'h5F5F606060605F605F5F6060605F6060;
  localparam [639:0]  W2 = 640'hFF2000C3E0C3DBF1DEC2F2C0CE011001C3FF0CD040CE2FAFCCBEEF3ECD2A02510BE13B32D200FDFFB3E90210221CC12F3E131EF0FDC011D3203FE1DE191123FA00FC33BCFBF110F1D213B03FED3EAA3E;
  localparam [59:0]   CB = 60'h00108007DFBF07F;
  // GENERATED END

  localparam [1:0] S_IDLE = 2'd0,  // waiting for bytes
                   S_HID  = 2'd1,  // hidden layer: 16 neurons x 64 pixels
                   S_OUT  = 2'd2,  // output layer: 10 outputs x 16 hidden bits
                   S_WAIT = 2'd3;  // two clocks: the pipeline runs empty

  localparam [1:0] D_SEG   = 2'd0,  // uo_out: recognised digit on the 7-segment display
                   D_LINK  = 2'd1,  // uo_out: byte for TinyNPU Lite
                   D_INDEX = 2'd2;  // uo_out: {done, 3'b0, digit}

  localparam [7:0] LINK_STREAM = 8'h41;  // TinyNPU Lite: STREAM, store in the destination buffer

  // ------------------------------------------------------------------
  // Reset and host-byte synchronisers
  // ------------------------------------------------------------------
  reg [1:0] rst_sync;
  always @(posedge clk) rst_sync <= {rst_sync[0], rst_n};
  wire rst = !rst_sync[1];

  // A byte is valid on every toggle of uio[2]. The host changes ui_in, CMD and
  // TARGET before the toggle, so they are stable when the edge is seen here.
  reg [2:0] stb_sync;
  always @(posedge clk) stb_sync <= {stb_sync[1:0], uio_in[2]};
  wire stb = stb_sync[2] ^ stb_sync[1];

  reg [7:0] rxd;
  reg       rxc, rxt;
  always @(posedge clk) begin
    if (stb_sync[1] ^ stb_sync[0]) begin
      rxd <= ui_in;
      rxc <= uio_in[3];
      rxt <= uio_in[4];
    end
  end

  // ------------------------------------------------------------------
  // State
  // ------------------------------------------------------------------
  reg [1:0]   state;
  reg [1:0]   disp;
  reg         loading;       // image bytes are expected
  reg         link_on;       // this image is streamed to TinyNPU Lite
  reg [3:0]   load_cnt;
  reg [127:0] px;            // 64 pixels x 2 bits, pixel 0 at the low end
  reg [9:0]   cnt;           // hidden layer: {neuron, pixel}; output layer: {output, hidden bit}
  reg         second;        // S_WAIT after the output layer (else after the hidden layer)
  reg [15:0]  hid;           // hidden bits
  reg signed [8:0] best;
  // Pipeline: (0) look up weight and input, (1) accumulate, (2) threshold / argmax
  reg signed [3:0] term;     // stage 0: what this step adds
  reg         p_v, p_out, p_first, p_last;
  reg [3:0]   p_idx;         //   neuron or output number
  reg signed [8:0] acc;      // stage 1: sum of the current neuron (0..192) or output score
  reg         fin, fin_out;  //   acc is complete
  reg [3:0]   fin_idx;
  reg [3:0]   digit;
  reg         done;
  reg [7:0]   link_data;
  reg         link_cmd, link_stb, link_pend, link_pend2;
  reg [3:0]   guard;         // keeps BUSY high until TinyNPU Lite has seen a link byte
  reg [1:0]   nb_sync;       // TinyNPU Lite's BUSY, synchronised
  reg [7:0]   out_reg;

  // ------------------------------------------------------------------
  // Stage 0: hidden layer, one pixel per clock; output layer, one hidden bit per clock
  // ------------------------------------------------------------------
  wire       in_hid = (state == S_HID);
  wire       in_out = (state == S_OUT);
  wire [3:0] hj = cnt[9:6];
  wire [5:0] hi = cnt[5:0];
  wire [1:0] pix     = px[{hi, 1'b0} +: 2];
  wire       w1_bit  = W1[cnt];
  wire [1:0] contrib = w1_bit ? pix : ~pix;                  // x or 3 - x

  wire [3:0] ok = cnt[7:4];
  wire [3:0] oj = cnt[3:0];
  wire signed [3:0] w2 = W2[{ok, oj, 2'b00} +: 4];

  always @(posedge clk) begin
    p_v     <= (in_hid || in_out) && !rst;
    p_out   <= in_out;
    p_first <= in_out ? (oj == 4'd0)  : (hi == 6'd0);
    p_last  <= in_out ? (oj == 4'd15) : (hi == 6'd63);
    p_idx   <= in_out ? ok : hj;
    term    <= in_out ? (hid[oj] ? w2 : 4'sd0) : $signed({2'b00, contrib});
  end

  // ------------------------------------------------------------------
  // Stage 1: accumulate
  // ------------------------------------------------------------------
  wire signed [5:0] cb       = CB[p_idx * 6 +: 6];
  wire signed [8:0] acc_base = !p_first ? acc : p_out ? {{3{cb[5]}}, cb} : 9'sd0;

  always @(posedge clk) begin
    if (p_v) acc <= acc_base + {{5{term[3]}}, term};
    fin     <= p_v && p_last && !rst;
    fin_out <= p_out;
    fin_idx <= p_idx;
  end

  // ------------------------------------------------------------------
  // Stage 2: threshold (hidden layer) or argmax (output layer)
  // ------------------------------------------------------------------
  wire signed [9:0] feat   = $signed({acc[8], acc}) - $signed({2'b00, TH[{fin_idx, 3'b000} +: 8]});
  wire [7:0] feat_s = (feat > 10'sd127) ? 8'd127 : (feat < -10'sd128) ? 8'h80 : feat[7:0];  // int8 feature
  wire       hid_bit = (feat > 10'sd0);
  wire       take    = (fin_idx == 4'd0) || (acc > best);

  // ------------------------------------------------------------------
  // Control
  // ------------------------------------------------------------------
  wire idle    = (state == S_IDLE);
  wire is_cmd  = stb && idle && rxc && !rxt;
  wire is_data = stb && idle && !rxc && !rxt && loading;
  wire is_fwd  = stb && idle && rxt;                         // a byte for TinyNPU Lite

  always @(posedge clk) begin
    // The byte appears on the outputs first; the strobe toggles one clock later.
    link_pend  <= 1'b0;
    link_pend2 <= link_pend;
    if (link_pend2) link_stb <= ~link_stb;
    nb_sync <= {nb_sync[0], uio_in[7]};
    if (link_pend) guard <= 4'd12;
    else if (guard != 4'd0) guard <= guard - 4'd1;

    if (rst) begin
      state     <= S_IDLE;
      disp      <= D_SEG;
      loading   <= 1'b0;
      link_on   <= 1'b0;
      load_cnt  <= 4'd0;
      cnt       <= 10'd0;
      done      <= 1'b0;
      digit     <= 4'd0;
      link_data <= 8'd0;
      link_cmd  <= 1'b0;
      link_stb  <= 1'b0;
      link_pend <= 1'b0;
      link_pend2 <= 1'b0;
      guard     <= 4'd0;
    end else begin
      case (state)
        S_IDLE: begin
          if (is_cmd) begin
            loading <= 1'b0;
            case (rxd[1:0])
              2'd0: disp <= D_SEG;
              2'd3: disp <= D_INDEX;
              default: begin                                 // 1: image, 2: image + link
                loading  <= 1'b1;
                load_cnt <= 4'd0;
                link_on  <= rxd[1];
                if (rxd[1]) disp <= D_LINK;
              end
            endcase
          end else if (is_data) begin
            px       <= {rxd, px[127:8]};
            load_cnt <= load_cnt + 4'd1;
            if (load_cnt == 4'd15) begin
              loading <= 1'b0;
              done    <= 1'b0;
              cnt     <= 10'd0;
              state   <= S_HID;
              if (link_on) begin                             // announce the 16 features
                link_data <= LINK_STREAM;
                link_cmd  <= 1'b1;
                link_pend <= 1'b1;
              end
            end
          end else if (is_fwd) begin
            link_data <= rxd;
            link_cmd  <= rxc;
            link_pend <= 1'b1;
            disp      <= D_LINK;
          end
        end

        S_HID: begin
          cnt <= cnt + 10'd1;
          if (cnt == 10'd1023) begin
            cnt    <= 10'd0;
            second <= 1'b0;
            state  <= S_WAIT;
          end
        end

        S_OUT: begin
          cnt <= cnt + 10'd1;
          if (cnt[7:0] == 8'd159) begin
            cnt    <= 10'd0;
            second <= 1'b1;
            state  <= S_WAIT;
          end
        end

        default: begin  // S_WAIT
          cnt <= cnt + 10'd1;
          if (cnt[0]) begin
            cnt   <= 10'd0;
            state <= second ? S_IDLE : S_OUT;
          end
        end
      endcase

      // Stage 2 of the pipeline
      if (fin && !fin_out) begin
        hid[fin_idx] <= hid_bit;
        if (link_on) begin
          link_data <= feat_s;
          link_cmd  <= 1'b0;
          link_pend <= 1'b1;
        end
      end
      if (fin && fin_out) begin
        if (take) begin
          best  <= acc;
          digit <= fin_idx;
        end
        if (fin_idx == 4'd9) done <= 1'b1;
      end
    end
  end

  // ------------------------------------------------------------------
  // Outputs
  // ------------------------------------------------------------------
  reg [6:0] seg;
  always @(*) begin
    case (digit)
      4'd0: seg = 7'h3F;
      4'd1: seg = 7'h06;
      4'd2: seg = 7'h5B;
      4'd3: seg = 7'h4F;
      4'd4: seg = 7'h66;
      4'd5: seg = 7'h6D;
      4'd6: seg = 7'h7D;
      4'd7: seg = 7'h07;
      4'd8: seg = 7'h7F;
      default: seg = 7'h6F;
    endcase
  end

  always @(posedge clk) begin
    case (disp)
      D_LINK:  out_reg <= link_data;
      D_INDEX: out_reg <= {done, 3'b000, digit};
      default: out_reg <= {1'b0, done ? seg : 7'h40};
    endcase
  end

  assign uo_out  = out_reg;
  // BUSY covers this chip, a link byte on its way and, while the link is in use,
  // TinyNPU Lite itself (LINK_BUSY on uio[7], wired to TinyNPU Lite's BUSY).
  wire busy = !idle || link_pend || link_pend2 || (guard != 4'd0) || ((disp == D_LINK) && nb_sync[1]);

  assign uio_out = {1'b0, done, busy, 3'b000, link_cmd, link_stb};
  assign uio_oe  = 8'b0110_0011;

  // List all unused inputs to prevent warnings
  wire _unused = &{ena, uio_in[6:5], uio_in[1:0], rxd[7:2] & {6{!idle}}, cnt[9:8] & {2{in_out}}, 1'b0};

endmodule
