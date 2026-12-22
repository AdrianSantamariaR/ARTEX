package db

import "testing"

func TestNormalizeURLDropsDefaultPort(t *testing.T) {
	for raw, want := range map[string]string{
		"https://app.example.test:443":     "https://app.example.test",
		"HTTPS://App.Example.test:443/":    "https://app.example.test",
		"http://app.example.test:80/login": "http://app.example.test/login",
		"https://[2001:db8::1]:443/x?q=1":  "https://[2001:db8::1]/x?q=1",
		"https://app.example.test:8443/x":  "https://app.example.test:8443/x",
		"http://app.example.test:443/x":    "http://app.example.test:443/x",
		"https://app.example.test:80/x":    "https://app.example.test:80/x",
	} {
		if got := normalizeURL(raw); got != want {
			t.Errorf("normalizeURL(%q) = %q, want %q", raw, got, want)
		}
	}
}

func TestUpsertEndpointDefaultPortIsOneAsset(t *testing.T) {
	d, assets, _ := testSetup(t)
	defer d.Close()
	const host = "api.defaultport-endpoint.com"
	defer d.Exec(`DELETE FROM assets WHERE root_domain = 'defaultport-endpoint.com'`) //nolint:errcheck

	first, err := assets.UpsertEndpoint(UpsertEndpointReq{URL: "http://" + host + "/login", Method: "POST"})
	if err != nil {
		t.Fatal(err)
	}
	second, err := assets.UpsertEndpoint(UpsertEndpointReq{URL: "http://" + host + ":80/login", Method: "POST"})
	if err != nil {
		t.Fatal(err)
	}
	if first != second {
		t.Errorf("the same endpoint is two assets: %d and %d", first, second)
	}
}

func TestUpsertHTTPServiceDefaultPortIsOneAsset(t *testing.T) {
	d, assets, _ := testSetup(t)
	defer d.Close()
	const host = "app.defaultport-asset.com"
	defer d.Exec(`DELETE FROM assets WHERE root_domain = 'defaultport-asset.com'`) //nolint:errcheck

	first, err := assets.UpsertHTTPService(UpsertHTTPServiceReq{URL: "https://" + host})
	if err != nil {
		t.Fatal(err)
	}
	second, err := assets.UpsertHTTPService(UpsertHTTPServiceReq{URL: "https://" + host + ":443/"})
	if err != nil {
		t.Fatal(err)
	}
	if first != second {
		t.Errorf("the same service is two assets: %d and %d", first, second)
	}
}
