#include "rknpu_support.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

int rknpu_support_open(void) {
    char name_buf[256] = {0};
    char date_buf[256] = {0};
    char desc_buf[256] = {0};
    int fd = open("/dev/dri/card1", O_RDWR);
    if (fd < 0) {
        return -errno;
    }

    struct drm_version version;
    memset(&version, 0, sizeof(version));
    version.name = name_buf;
    version.name_len = sizeof(name_buf);
    version.date = date_buf;
    version.date_len = sizeof(date_buf);
    version.desc = desc_buf;
    version.desc_len = sizeof(desc_buf);

    if (ioctl(fd, DRM_IOCTL_VERSION, &version) < 0) {
        int saved_errno = errno;
        close(fd);
        return -saved_errno;
    }
    return fd;
}

int rknpu_support_close(int fd) {
    if (fd < 0) {
        return 0;
    }
    return close(fd);
}

int rknpu_support_reset(int fd) {
    struct rknpu_action action = {
        .flags = RKNPU_ACT_RESET,
        .value = 0,
    };
    if (ioctl(fd, DRM_IOCTL_RKNPU_ACTION, &action) < 0) {
        return -errno;
    }
    return 0;
}

int rknpu_support_submit(int fd, struct rknpu_submit *submit) {
    if (ioctl(fd, DRM_IOCTL_RKNPU_SUBMIT, submit) < 0) {
        return -errno;
    }
    return 0;
}

int rknpu_support_buffer_alloc(int fd, size_t size, uint32_t flags, struct rknpu_support_buffer *buffer) {
    struct rknpu_mem_create create = {
        .flags = flags | RKNPU_MEM_NON_CACHEABLE,
        .size = (uint32_t)size,
    };
    struct rknpu_mem_map map_args;
    void *map;

    memset(buffer, 0, sizeof(*buffer));
    if (ioctl(fd, DRM_IOCTL_RKNPU_MEM_CREATE, &create) < 0) {
        return -errno;
    }

    memset(&map_args, 0, sizeof(map_args));
    map_args.handle = create.handle;
    if (ioctl(fd, DRM_IOCTL_RKNPU_MEM_MAP, &map_args) < 0) {
        int saved_errno = errno;
        struct rknpu_mem_destroy destroy = {
            .handle = create.handle,
            .obj_addr = create.obj_addr,
        };
        ioctl(fd, DRM_IOCTL_RKNPU_MEM_DESTROY, &destroy);
        return -saved_errno;
    }

    map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, map_args.offset);
    if (map == MAP_FAILED) {
        int saved_errno = errno;
        struct rknpu_mem_destroy destroy = {
            .handle = create.handle,
            .obj_addr = create.obj_addr,
        };
        ioctl(fd, DRM_IOCTL_RKNPU_MEM_DESTROY, &destroy);
        return -saved_errno;
    }

    buffer->map = map;
    buffer->dma_addr = create.dma_addr;
    buffer->obj_addr = create.obj_addr;
    buffer->handle = create.handle;
    buffer->size = size;
    return 0;
}

void rknpu_support_buffer_free(int fd, struct rknpu_support_buffer *buffer) {
    if (buffer == NULL) {
        return;
    }
    if (buffer->map != NULL && buffer->size != 0) {
        munmap(buffer->map, buffer->size);
    }
    if (fd >= 0 && buffer->handle != 0) {
        struct rknpu_mem_destroy destroy = {
            .handle = buffer->handle,
            .obj_addr = buffer->obj_addr,
        };
        ioctl(fd, DRM_IOCTL_RKNPU_MEM_DESTROY, &destroy);
    }
    memset(buffer, 0, sizeof(*buffer));
}
