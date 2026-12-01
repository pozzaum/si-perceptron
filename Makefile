
CC = gcc
CFLAGS = -Wall -Wextra -std=c11

TARGET = build/perceptron.exe

SRC = src/main.c src/perceptron.c

all: $(TARGET)

$(TARGET): $(SRC) src/perceptron.h
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET)

run: all
	./$(TARGET)

clean:
	del /Q build\perceptron.exe

.PHONY: all run clean
