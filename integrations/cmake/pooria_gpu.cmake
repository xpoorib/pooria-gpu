# Read inside POORIA Game's or POORIA Vision's own, unmodified CMake build
# (CMAKE_PROJECT_<name>_INCLUDE; see tools/build.sh). Both hand names they do
# not know to por_core_native_find(); this puts the GPU natives in between.
function(pgpu_join)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/runtime/pg_core.c")
    set(host runtime/pg_core.c)
  else()
    set(host runtime/pv_bridge.c)
  endif()
  set_property(SOURCE ${host} APPEND PROPERTY COMPILE_DEFINITIONS por_core_native_find=pgpu_chain_find)
  file(GLOB sources "${PGPU_ROOT}/native/*.c")
  target_sources(pooria PRIVATE ${sources} "${PGPU_ROOT}/integrations/cmake/chain.c")
  target_include_directories(pooria PRIVATE "${PGPU_ROOT}/native" "${PGPU_ROOT}/third_party/webgpu")
  target_link_libraries(pooria PUBLIC ${CMAKE_DL_LIBS})
endfunction()
cmake_language(DEFER CALL pgpu_join)
