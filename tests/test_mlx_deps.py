import sys

def test_mlx_lm():
    try:
        from mlx_lm import load
        print("mlx-lm: OK")
        return True
    except Exception as e:
        print(f"mlx-lm: FAIL - {e}")
        return False

def test_mlx_audio():
    try:
        import mlx_audio
        print("mlx-audio: OK")
        return True
    except Exception as e:
        print(f"mlx-audio: FAIL - {e}")
        return False

def test_mlx():
    try:
        import mlx.core as mx
        print(f"mlx: OK (version: {mx.__version__ if hasattr(mx, '__version__') else 'unknown'})")
        return True
    except Exception as e:
        print(f"mlx: FAIL - {e}")
        return False

if __name__ == "__main__":
    test_mlx()
    test_mlx_lm()
    test_mlx_audio()
