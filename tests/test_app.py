import pytest

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_scoring_returns_the_deployed_score(client):
    response = client.get("/scoring")
    assert response.status_code == 200
    assert 0.0 <= response.get_json()["score"] <= 1.0


def test_summarystats(client):
    response = client.get("/summarystats")
    assert response.status_code == 200
    assert "Age" in response.get_json()


@pytest.mark.filterwarnings("ignore::UserWarning")  # model pickle version
def test_prediction(client, sample_csv):
    response = client.post("/prediction", json={"file_name": str(sample_csv)})
    assert response.status_code == 200
    predictions = response.get_json()
    assert len(predictions) == 200
    assert set(predictions) <= {0, 1}
