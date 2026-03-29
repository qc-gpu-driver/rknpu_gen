#ifndef RKNPU_SUPPORT_H
#define RKNPU_SUPPORT_H

#include <stddef.h>
#include <stdint.h>

#include "rknpu-ioctl.h"

struct rknpu_support_buffer {
    void *map;
    uint64_t dma_addr;
    uint64_t obj_addr;
    uint32_t handle;
    size_t size;
};

int rknpu_support_open(void);
int rknpu_support_close(int fd);
int rknpu_support_reset(int fd);
int rknpu_support_submit(int fd, struct rknpu_submit *submit);
int rknpu_support_buffer_alloc(int fd, size_t size, uint32_t flags, struct rknpu_support_buffer *buffer);
void rknpu_support_buffer_free(int fd, struct rknpu_support_buffer *buffer);

#endif
