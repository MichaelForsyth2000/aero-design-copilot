import json
from types import SimpleNamespace

import httpx2
import anthropic
import pytest
from fastapi.testclient import TestClient

from aero_copilot.api import make_app
from aero_copilot.car_model import CarModel
from aero_copilot.copilot import Conversation, Workbench, check_numbers, explain, wing_results
from aero_copilot.shape import SIZES, CarShape
from test_api import cars  # noqa: F401, the sixty made-up cars

CAR = CarShape(1000, 280, 400, 200, 160, 120)


@pytest.fixture(scope="module")
def model(cars):  # noqa: F811
    return CarModel(cars)


@pytest.fixture
def bench(model):
    bench = Workbench(model)
    bench.add(CAR)
    return bench


def text(words):
    block = SimpleNamespace(type="text", text=words)
    return SimpleNamespace(stop_reason="end_turn", content=[block], usage=None)


def call(name, **inputs):
    block = SimpleNamespace(type="tool_use", id=f"call_{name}", name=name, input=inputs)
    return SimpleNamespace(stop_reason="tool_use", content=[block], usage=None)


class FakeClaude:
    """Gives prepared replies, and keeps what it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []
        self.beta = SimpleNamespace(messages=self)

    def create(self, **request):
        self.sent.append(list(request["messages"]))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def use(bench, name, **inputs):
    return json.loads(bench.tools[name].call(inputs))


def test_numbers_are_matched_to_what_the_tools_returned():
    source = '{"drag": 0.3232, "change": -12.4, "length": 1100, "share": 0.94, "low": 0.167}'
    good = "Drag falls 12.4% to 0.323 (0.17-0.32) at 1,100 mm or 1.1 m, right 94% of the time in SU2."
    assert check_numbers(good, [source]) == []
    assert check_numbers("Drag is 0.332, down 13%, at 1,200 mm.", [source]) == ["0.332", "13%", "1,200 mm"]


def test_predicting_a_changed_car(bench):
    answer = use(bench, "predict_car", start_design=1, changes=[{"size": "width", "mm": 350}])
    assert answer["design"] == 2
    assert answer["predicted_drag"] == pytest.approx(0.35, abs=0.01)
    assert answer["drag_change_percent"] == pytest.approx(-12.5, abs=2)


def test_sizes_that_were_never_simulated_get_no_prediction(bench):
    with pytest.raises(ValueError, match="only simulated from"):
        use(bench, "predict_car", start_design=1, changes=[{"size": "length", "mm": 2000}])


def test_the_search_keeps_to_the_limits(bench):
    answer = use(
        bench, "find_lower_drag", start_design=1, keep=["length"],
        limits=[{"size": "width", "least_mm": 380, "most_mm": 2000}],
    )
    assert answer["sizes_mm"]["length"] == 1000
    assert 380 <= answer["sizes_mm"]["width"] < 390
    assert answer["space_change_percent"] > -0.2


def test_a_search_with_no_possible_answer_says_so(bench):
    limits = [{"size": "length", "least_mm": 0, "most_mm": 820}]
    with pytest.raises(ValueError, match="litres of space"):
        use(bench, "find_lower_drag", start_design=1, keep=["width", "height"], limits=limits)


def test_simulated_cars_can_be_looked_up(bench, cars):  # noqa: F811
    answer = use(
        bench, "find_simulated_cars", sort_by="drag", highest_first=False, how_many=2, limits=[]
    )
    assert [car["car"] for car in answer["cars"]] == cars["cd"].nsmallest(2).index.tolist()


def test_wing_methods_are_not_matched_start_by_start():
    """Claude once did this, because nothing said that the starts were different wings."""
    results = wing_results()
    assert "different wings" in results["how_to_compare_them"]
    below = [row["starts_that_got_below_80_counts"] for row in results["ai_search_against_adjoint"]]
    assert below == [3, 2]


def test_a_whole_conversation(model):
    claude = FakeClaude(
        call("predict_car", start_design=1, changes=[{"size": "width", "mm": 350}]),
        call("show_car", design=2),
        text("I made it 350 mm wide."),
        text("It is still 350 mm wide."),
    )
    talk = Conversation(model, claude)
    answer = talk.ask("Make it 350 mm wide", CAR)
    assert answer["sizes"]["width"] == 350
    assert answer["unsupported"] == []
    assert [step["tool"] for step in answer["steps"]] == ["predict_car", "show_car"]
    talk.ask("And now?", CarShape(**answer["sizes"]))
    # Each request repeats the one before it word for word, then adds to it
    for earlier, later in zip(claude.sent, claude.sent[1:]):
        assert later[: len(earlier)] == earlier


def test_a_made_up_number_is_sent_back_and_then_flagged(model):
    corrected = Conversation(model, FakeClaude(text("Drag is 0.777."), text("I cannot say.")))
    answer = corrected.ask("What is the drag?", CAR)
    assert (answer["text"], answer["unsupported"]) == ("I cannot say.", [])
    assert answer["unsupported_at_first"] == ["0.777"]
    stubborn = Conversation(model, FakeClaude(text("Drag is 0.777."), text("It is 0.777.")))
    assert stubborn.ask("What is the drag?", CAR)["unsupported"] == ["0.777"]


def test_a_tool_mistake_goes_back_to_claude(model):
    claude = FakeClaude(call("show_car", design=9), text("Sorry, there is no such design."))
    answer = Conversation(model, claude).ask("Show the other one", CAR)
    assert answer["steps"][0]["worked"] is False
    assert claude.sent[-1][-1]["content"][0]["is_error"]


def test_a_failed_message_is_forgotten(model):
    reached_limit = SimpleNamespace(stop_reason="max_tokens", content=[], usage=None)
    talk = Conversation(model, FakeClaude(call("show_car", design=1), reached_limit, text("Hello.")))
    with pytest.raises(Exception, match="cut short"):
        talk.ask("Hi", CAR)
    assert talk.messages == [] and talk.sources == []
    assert talk.ask("Hi", CAR)["text"] == "Hello."


def test_the_page_can_chat(cars):  # noqa: F811
    lost = anthropic.APIConnectionError(request=httpx2.Request("POST", "http://test"))
    claude = FakeClaude(text("Hello."), text("Hello again."), lost)
    page = TestClient(make_app(cars, claude=claude))
    message = {"text": "Hi", "sizes": {size: getattr(CAR, size) for size in SIZES}}
    first = page.post("/api/chat", json=message).json()
    second = page.post("/api/chat", json=message | {"chat": first["chat"]}).json()
    assert second["chat"] == first["chat"]
    assert len(claude.sent[-1]) == 3
    failed = page.post("/api/chat", json=message)
    assert failed.status_code == 502
    assert "internet" in failed.json()["detail"]


def test_a_missing_sign_in_is_explained():
    error = TypeError("Could not resolve authentication method.")
    assert "API key" in explain(error)
    assert explain(KeyError("a mistake in my code")) is None
