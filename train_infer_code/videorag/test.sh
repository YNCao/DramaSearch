curl -X POST \
     -H "Content-Type: application/json" \
     -d '{"query":"探索 ", "type":"caption","top_k":3, "return_scores":true}' \
     http://127.0.0.1:8015/api/v1/retrieve
