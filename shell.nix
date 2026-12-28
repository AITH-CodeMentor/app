{ pkgs ? import <nixpkgs> { } }:

let
  base = pkgs.python313;
  # Wheels such as ONNX Runtime have their own RUNPATH. Link the runtime
  # libraries into this interpreter so dlopen can reuse them.
  python = if !pkgs.stdenv.isLinux then base else
    pkgs.runCommand "code-mentor-python-${base.version}" {
      nativeBuildInputs = [ pkgs.patchelf ];
    } ''
      mkdir -p "$out/bin"
      ln -s ${base}/lib "$out/lib"
      install -m755 ${base}/bin/python${base.pythonVersion} "$out/bin/python${base.pythonVersion}"
      cd "$out/bin"
      ln -s python${base.pythonVersion} python3
      ln -s python3 python
      patchelf --add-needed ${pkgs.stdenv.cc.cc.lib}/lib/libstdc++.so.6 \
        --add-needed ${pkgs.zlib}/lib/libz.so.1 \
        python${base.pythonVersion}
    '';
in
pkgs.mkShell {
  packages = [ python pkgs.git pkgs.gnumake pkgs.nodejs pkgs.uv ];

  shellHook = ''
    if [ ! -r "''${SSL_CERT_FILE:-}" ]; then
      export SSL_CERT_FILE="${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
    fi
    venv="$PWD/.direnv/${builtins.baseNameOf python.outPath}"
    if [ ! -x "$venv/bin/python" ]; then
      ${python}/bin/python -m venv "$venv"
    fi
    source "$venv/bin/activate"
    unset venv
  '';
}
