from resolve.graph.tools import lookup_order


def test_lookup_known_order_is_case_insensitive():
    result = lookup_order.invoke({"order_id": " nw-1003 "})
    assert "NW-1003" in result
    assert "payment failed" in result


def test_lookup_unknown_order():
    assert lookup_order.invoke({"order_id": "NW-9999"}) == "No order found with ID NW-9999."
