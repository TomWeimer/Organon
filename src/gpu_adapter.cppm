module;

#include <organon/organon.hpp>

export module organon.gpu_adapter;

export namespace hyle {
    using hyle::DeviceAddress;
    using hyle::PhysicalPageHandle;
    using hyle::BakedGraphHandle;
    using hyle::GpuAdapter;
}

export namespace organon {
    using organon::GpuAdapter;
    using organon::PhysicalPageHandle;
    using organon::BakedGraphHandle;
    using organon::DEFAULT_SLAB_SIZE;
    using organon::DEFAULT_REBAR_SIZE;
    using organon::DEFAULT_PAGE_SIZE;
    using organon::LARGE_PAGE_SIZE;
}
