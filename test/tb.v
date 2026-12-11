`default_nettype none
`timescale 1ns / 1ps

/* This testbench just instantiates the module and makes some convenient wires
   that can be driven / tested by the cocotb test.py.
*/
module tb ();

  // Dump the signals to a FST file. You can view it with gtkwave or surfer.
  initial begin
    $dumpfile("tb.fst");
    $dumpvars(0, tb);
    #1;
  end

  // Wire up the inputs and outputs:
  reg clk;
  reg rst_n;
  reg ena;
  reg [7:0] ui_in;
  reg [7:0] uio_in;
  wire [7:0] uo_out;
  wire [7:0] uio_out;
  wire [7:0] uio_oe;
`ifdef GL_TEST
  wire VPWR = 1'b1;
  wire VGND = 1'b0;
`endif

  // Outputs of TinyNPU Lite (instantiated below)
  wire [7:0] npu_uo_out;
  wire [7:0] npu_uio_out;
  wire [7:0] npu_uio_oe;

  tt_um_graffit1_tinybnn user_project (

      // Include power ports for the Gate Level test:
`ifdef GL_TEST
      .VPWR(VPWR),
      .VGND(VGND),
`endif

      .ui_in  (ui_in),    // Dedicated inputs
      .uo_out (uo_out),   // Dedicated outputs
      .uio_in ({npu_uio_out[4], uio_in[6:0]}),  // IOs: Input path; uio[7] = LINK_BUSY
      .uio_out(uio_out),  // IOs: Output path
      .uio_oe (uio_oe),   // IOs: Enable path (active high: 0=input, 1=output)
      .ena    (ena),      // enable - goes high when design is selected
      .clk    (clk),      // clock
      .rst_n  (rst_n)     // not reset
  );

  // TinyNPU Lite on a second board, wired to TinyBNN's link outputs:
  // TinyBNN uo_out -> TinyNPU Lite ui_in, uio[0] -> uio[0] (strobe), uio[1] -> uio[1] (command flag),
  // and TinyNPU Lite uio[4] (BUSY) -> TinyBNN uio[7] (LINK_BUSY).
  tt_um_graffit1_tinynpu_lite npu (
      .ui_in  (uo_out),
      .uo_out (npu_uo_out),
      .uio_in ({6'b0, uio_out[1:0]}),
      .uio_out(npu_uio_out),
      .uio_oe (npu_uio_oe),
      .ena    (ena),
      .clk    (clk),
      .rst_n  (rst_n)
  );

endmodule

// RTL of TinyNPU Lite (a copy of src/project.v of the tt-tinynpu-lite repository)
`include "tinynpu_lite.v"
