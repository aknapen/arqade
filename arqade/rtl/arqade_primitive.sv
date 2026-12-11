`timescale 1ns/1ps

// One predecoding primitive: if it is enabled and every syndrome it checks is
// active, it fires, clearing those syndromes. Its `correction` bit is XORed
// into the observables the primitive flips by the module that instantiates it.
//
// `enable` gates the primitive by decode window (window masks); primitives
// that run in every window tie it to 1'b1.
module arqade_primitive #(
    parameter NUM_SYNDROME_BITS = 2
) (
    input                          enable,
    input  [NUM_SYNDROME_BITS-1:0] syndrome_in,

    output                         correction,
    output [NUM_SYNDROME_BITS-1:0] syndrome_out
);
    assign correction = enable & (&syndrome_in);

    // Clear the syndromes when the primitive fires
    assign syndrome_out = syndrome_in ^ {NUM_SYNDROME_BITS{correction}};
endmodule
