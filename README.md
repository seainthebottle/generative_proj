# VentFlow

침습적 인공호흡기를 쓰는 성인 ICU 환자에서, 특정 시점에 발관할 경우와 유지할 경우의 이후 24시간 임상 경과를 생성해 임상의의 판단에 참고 자료로 제공하는 연구 프로젝트입니다. 발관 여부를 권고하지 않습니다.

전체 계획은 [project_plan.md](project_plan.md)를 따릅니다.

## 데이터

- MIMIC-IV v3.1 (PostgreSQL, 읽기 전용)을 사용합니다. PhysioNet credentialed access와 데이터 사용 약정(DUA)이 필요합니다.
- 환자 단위 자료는 외부 서비스(온라인 LLM 포함)로 보내지 않습니다. 자세한 원칙은 계획서 2.5를 따릅니다.
- `data/`, `outputs/`, `.env`는 버전 관리에서 제외됩니다.

## 설치

1. 장치에 맞는 PyTorch를 먼저 설치합니다.
   - macOS (Apple Silicon, MPS): `python -m pip install torch`
   - NVIDIA GPU (CUDA): [pytorch.org](https://pytorch.org/get-started/locally/)에서 설치된 CUDA 버전에 맞는 명령을 사용합니다. 예: `python -m pip install torch --index-url https://download.pytorch.org/whl/cu124`
   - CPU만: `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`
2. 나머지 의존성을 설치합니다.
   ```bash
   python -m pip install -r requirements.txt
   ```
3. 접속 설정을 만듭니다.
   ```bash
   cp .env.example .env   # 접속 정보·스키마·MIMIC 버전을 채웁니다
   ```

## 장치

기본은 CUDA → MPS → CPU 순서의 자동 선택이며, `--device {auto,cuda,mps,cpu}`로 지정할 수 있습니다(계획서 8장).

## 테스트

```bash
python -m pytest
```

테스트는 실제 환자 자료 없이 형식만 같은 합성 입력으로 동작합니다.
