import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os
from mlflow.tracking import MlflowClient

# MLflow Client 초기화
client = MlflowClient()

# 이 줄이 빠지면 로컬 서버(localhost:5000)를 찾지 못할 수 있음
tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
mlflow.set_tracking_uri(tracking_uri)

# production alias로 모델 불러오기 (버전 번호 몰라도 됨!)
model_uri = "models:/iris_classifier@production"
loaded_model = mlflow.sklearn.load_model(model_uri)
print("✅ Production 모델 로드 완료!")

# 새 데이터로 예측
iris = load_iris()
X, y = iris.data, iris.target
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

predictions = loaded_model.predict(X_test)
acc = accuracy_score(y_test, predictions)
print(f"🎯 Production 모델 정확도: {acc:.4f}")
# 두 번째로 좋은 모델 Version 2로 등록
# 2. run_results 리스트 정의 및 데이터 채우기
#runs = client.search_runs(experiment_ids=["0"])
#run_results = []
#for run in runs:
#    run_results.append({
    #     "run_id": run.info.run_id,
    #     "accuracy": run.data.metrics.get("accuracy", 0) # 메트릭 이름 확인 필요
    # })

# 3. 이제 기존 코드가 정상 작동함 (정확도 순 정렬 후 2순위 추출)
#if len(run_results) > 1:
#    second_best = sorted(run_results, key=lambda x: x["accuracy"], reverse=True)[1]
#    print(f"🥈 2위 모델 Run ID: {second_best['run_id']}, 정확도: {second_best['accuracy']}")
#else:
#    print("⚠️ 비교할 수 있는 충분한 Run 결과가 없습니다.")
#second_best = sorted(run_results, key=lambda x: x["accuracy"], reverse=True)[1]
#mlflow.register_model(second_best["model_uri"], "iris_classifier")

# Version 2에 production alias 설정
#client.set_registered_model_alias("iris_classifier", "production", 2)
#print("🚀 Version 2 → production!")

# 현재 production 확인
#current = client.get_model_version_by_alias("iris_classifier", "production")
#print(f"현재 production: Version {current.version}")

# ─── 문제 발생! 롤백 시나리오 ───
#print("\n⚠️  Version 2에서 문제 발생! 롤백합니다...")

# alias만 변경 → 즉시 롤백!
#client.set_registered_model_alias("iris_classifier", "production", 1)

#current = client.get_model_version_by_alias("iris_classifier", "production")

