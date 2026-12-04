CC ?= gcc
CFLAGS ?= -O2 -std=c11 -Wall

all: vajra_detml vajra_cnn_q24

vajra_detml: src/vajra_detml.c
	$(CC) $(CFLAGS) src/vajra_detml.c -o vajra_detml

vajra_cnn_q24: src/vajra_cnn_q24.c
	$(CC) $(CFLAGS) src/vajra_cnn_q24.c -o vajra_cnn_q24

# Q16.16 MLP  -> ~97.85%
mlp-train: vajra_detml
	./vajra_detml 16

# Q8.24 CNN   -> ~99%   (args: epochs train_count lr mom)
cnn-train: vajra_cnn_q24
	./vajra_cnn_q24 18 60000 167772 8388608

clean:
	rm -f vajra_detml vajra_cnn_q24 vajra_weights.bin

.PHONY: all mlp-train cnn-train clean
