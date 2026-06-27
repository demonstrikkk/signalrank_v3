.PHONY: sample-rank full-rank full-rank-fast validate validate-sample validate-full test app backend frontend dev build-frontend calibrate review-pack clean clean-outputs final-run final-run-clean final-run-test zip

sample-rank:
	python -m ranker.rank --candidates data/sample_candidates.json --out outputs/sample_submission.csv --top-k 50

full-rank:
	python -m ranker.rank --candidates data/candidates.jsonl --out outputs/submission.csv --top-k 100 --prefilter-k 10000

full-rank-fast:
	python -m ranker.rank --candidates data/candidates.jsonl --out outputs/submission.csv --top-k 100 --prefilter-k 5000

validate: validate-full

validate-sample:
	python data/validate_submission.py outputs/sample_submission.csv

validate-full:
	python data/validate_submission.py outputs/submission.csv

test:
	pytest -q

app:
	uvicorn app.backend.main:app --reload --port 8000

backend:
	uvicorn app.backend.main:app --reload --port 8000

frontend:
	cd app/frontend && npm run dev

dev:
	@echo "Start backend with: make backend"
	@echo "Start frontend with: make frontend"

build-frontend:
	cd app/frontend && npm run build

calibrate:
	python -m ranker.calibration --labels outputs/manual_review_labels.csv --out outputs/calibration_report.json --recheck-out outputs/calibration_candidates_to_recheck.csv --analysis outputs/analysis.json

review-pack:
	python scripts/extract_top100_review_pack.py --candidates data/candidates.jsonl --review outputs/review_queue.csv

clean:
	rm -f outputs/*.csv outputs/*.json

clean-outputs:
	python scripts/clean_outputs.py --archive

final-run:
	python scripts/final_run.py --full --prefilter-k 5000 --top-k 100

final-run-clean:
	python scripts/final_run.py --full --prefilter-k 5000 --top-k 100 --archive-old

final-run-test:
	python scripts/final_run.py --full --prefilter-k 5000 --top-k 100 --archive-old --run-tests

zip:
	cd .. && zip -r signalrank_v3_project.zip signalrank_v3 -x 'signalrank_v3/data/candidates.jsonl' 'signalrank_v3/.venv/*' 'signalrank_v3/app/frontend/node_modules/*'
