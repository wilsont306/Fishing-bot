# Builds the C detector for Linux or macOS. On Windows use build.bat.
CC ?= cc
CFLAGS ?= -O3 -std=c99 -Wall -Wextra -Werror -fPIC -fvisibility=hidden

ifeq ($(shell uname -s),Darwin)
LIB := libvision.dylib
else
LIB := libvision.so
endif

$(LIB): vision.c
	$(CC) $(CFLAGS) -shared -o $@ $<

clean:
	rm -f libvision.so libvision.dylib vision.dll

.PHONY: clean
