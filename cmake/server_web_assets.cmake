# Embed the pure-HTML/CSS/JS web console assets into a generated C source.
if(NOT DEFINED SLUICE_WEB_ASSETS_C)
    set(SLUICE_WEB_ASSETS_C "${CMAKE_BINARY_DIR}/server_web_assets.c")
    set(_sluice_web_dir "${CMAKE_SOURCE_DIR}/src/server/web")
    set(_sluice_web_gen "${CMAKE_SOURCE_DIR}/tools/gen_web_assets.py")

    add_custom_command(
        OUTPUT "${SLUICE_WEB_ASSETS_C}"
        COMMAND python3 -I "${_sluice_web_gen}" "${SLUICE_WEB_ASSETS_C}" "${_sluice_web_dir}"
        DEPENDS
            "${_sluice_web_gen}"
            "${_sluice_web_dir}/index.html"
            "${_sluice_web_dir}/app.css"
            "${_sluice_web_dir}/md.js"
            "${_sluice_web_dir}/app.js"
            "${_sluice_web_dir}/fonts/geist-latin-wght.woff2"
            "${_sluice_web_dir}/fonts/geist-mono-latin-wght.woff2"
            "${_sluice_web_dir}/fonts/OFL.txt"
        COMMENT "Generating embedded web console assets"
        VERBATIM
    )
endif()
