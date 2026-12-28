def test_web_interface_is_served(make_app):
    c = make_app().test_client()
    r = c.get("/app")
    assert r.status_code == 200
    assert b"Brain Tumor Analysis" in r.data and b"Not a medical diagnosis" in r.data
    assert c.get("/").get_json()["ui"] == "/app"
