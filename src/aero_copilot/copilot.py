"""Ask for a car design in plain English.

Claude decides which of my tools to use and explains what came back. It never works out a drag
value itself, and check_numbers() looks up every number it writes in what the tools returned.
"""

import json
import re
from pathlib import Path
from typing import Literal, TypedDict

import anthropic
import pandas as pd
from anthropic import beta_tool

from aero_copilot.optimise import volume
from aero_copilot.shape import SIZES, CarShape

MODEL = "claude-opus-5-6"
MOST_ROUNDS = 8  # tool rounds in one answer, so a confused run cannot go on for ever
RESULTS = Path("results")

INSTRUCTIONS = """\
You are the copilot in a tool for designing low-drag cars. The cars are Ahmed bodies: simple
car-shaped blocks about 1 m long, set by six sizes. A model trained on simulated cars predicts their
drag and lift coefficients. The project also has finished results on aircraft wings.

How to work:
- Get every number from a tool, or from the person's own message. Never estimate one, recall one, or
  work one out yourself. The tools already return the changes and percentages you need.
- Each message starts with the design on the person's screen. "This car" or "my car" means that one.
- When you change or improve a car, show the result on the screen with show_car, unless the person
  only wants a comparison.
- If the person fixes or limits a size, pass that to find_lower_drag as a limit. Use exactly their
  limits and add none of your own.
- If a request could mean two things, choose the likelier one and say which you chose.

How to answer:
- Start with the answer, in two to four short sentences of plain English. No headings, lists, bold
  text or tables.
- Write numbers as digits, rounded no further than the tools gave them. Give sizes in mm.
- Whenever you give a predicted drag or lift, give its range too, and call it a prediction. Only
  simulated cars and wings have simulated values.
- If a tool says a shape is unusual, or that its prediction cannot be trusted, say so.
- If the tools cannot answer, say that plainly and say what you can do instead. They know nothing
  about fuel use, top speed, cost, strength, safety, noise, or real road cars, and they cannot
  predict or redesign a wing. They only look up the wing results.
"""

Size = Literal["length", "height", "width", "nose_diameter", "slant_length", "slant_height"]


class Change(TypedDict):
    size: Size
    mm: float


class Limit(TypedDict):
    size: Size
    least_mm: float
    most_mm: float


class Problem(Exception):
    """Something went wrong that the person should read about."""


class Workbench:
    """The designs in one conversation, and the tools that Claude can use on them."""

    def __init__(self, model):
        self.model = model
        self.designs = []  # design 1 is the first one, and so on
        self.shown = None  # the number of the design to put on the screen
        self.tools = {tool.name: tool for tool in self.make_tools()}

    def add(self, shape):
        """The number of this design, which is a new one unless it came up before."""
        if shape not in self.designs:
            self.designs.append(shape)
        return self.designs.index(shape) + 1

    def get(self, number):
        if not 1 <= number <= len(self.designs):
            raise ValueError(f"there is no design {number}")
        return self.designs[number - 1]

    def space(self, shape):
        return float(volume(pd.DataFrame([vars(shape)])).iloc[0])

    def describe(self, shape):
        """What Claude is told about a design, rounded to what is worth quoting."""
        answer = self.model.predict(shape)
        closest = answer["closest_car"]
        facts = {
            "design": self.add(shape),
            "sizes_mm": sizes_of(shape),
            "rear_slope_degrees": round(answer["slant_angle"], 1),
            "space_inside_litres": round(self.space(shape), 1),
            "predicted_drag": round(answer["cd"], 3),
            "drag_range": [round(value, 3) for value in answer["cd_range"]],
            "predicted_lift": round(answer["cl"], 3),
            "lift_range": [round(value, 3) for value in answer["cl_range"]],
            "ranges_aim_to_hold_the_simulated_value": "90% of the time",
            "closest_simulated_car": closest,
            "closest_car_simulated_drag": round(float(self.model.cars.loc[closest, "cd"]), 3),
        }
        if answer["unusual"]:
            facts["warning"] = "Few simulated cars are shaped like this, so trust it less."
        return facts

    def compare(self, before, after):
        """The new design, and how it differs from the one it came from."""
        old, new = (self.model.predict(shape)["cd"] for shape in [before, after])
        change = 100 * (new / old - 1)
        room = 100 * (self.space(after) / self.space(before) - 1)
        return self.describe(after) | {
            "compared_with_design": self.add(before),
            "drag_before": round(old, 3),
            "drag_change": round(new - old, 3),
            "drag_change_percent": round(change, 1),
            "space_change_percent": round(room, 1),
        }

    def make_tools(self):
        @beta_tool
        def predict_car(start_design: int, changes: list[Change]) -> str:
            """Predict the drag and lift of a car, after changing some of its sizes.

            Pass an empty list of changes to predict a design as it is.

            Args:
                start_design: The number of the design to start from.
                changes: The new value of each size to change, in mm. nose_diameter is how round the
                    front edges are, slant_length is how far the rear slope reaches along the car,
                    and slant_height is how far it drops.
            """
            before = self.get(start_design)
            sizes = vars(before) | {change["size"]: change["mm"] for change in changes}
            for change in changes:
                low, high = self.model.limits.loc[["min", "max"], change["size"]].round()
                if not low <= change["mm"] <= high:
                    raise ValueError(
                        f"no prediction: {change['size']} was only simulated from {low:.0f} to "
                        f"{high:.0f} mm, and the model cannot be trusted outside that"
                    )
            after = CarShape(**sizes)
            return json.dumps(self.compare(before, after) if changes else self.describe(after))

        @beta_tool
        def find_lower_drag(
            start_design: int,
            keep: list[Size],
            limits: list[Limit],
            least_space_litres: float | None = None,
        ) -> str:
            """Search for the car with the least predicted drag. Sizes may change unless kept.

            The new car has at least as much space inside as the start design, unless
            least_space_litres says otherwise.

            Args:
                start_design: The number of the design to improve.
                keep: The sizes that must stay exactly as they are.
                limits: The least and most allowed for a size, in mm. For "under 1100", use 0 as the
                    least.
                least_space_litres: Only when the person asks for a certain amount of space.
            """
            before = self.get(start_design)
            rules = {limit["size"]: (limit["least_mm"], limit["most_mm"]) for limit in limits}
            rules |= {size: (getattr(before, size),) * 2 for size in keep}
            after = CarShape(**self.model.improve(before, rules, least_space_litres))
            answer = self.compare(before, after)
            answer["note"] = "A prediction that has not been simulated."
            if answer["drag_change"] >= 0:
                answer["note"] += " No car with less drag was found under these rules."
            return json.dumps(answer)

        @beta_tool
        def find_simulated_cars(
            sort_by: Literal["drag", "lift", Size],
            highest_first: bool,
            how_many: int,
            limits: list[Limit],
            car_number: int | None = None,
        ) -> str:
            """Look up cars that were really simulated, with their simulated drag and lift.

            Args:
                sort_by: What to put them in order of.
                highest_first: True for the highest first, false for the lowest first.
                how_many: How many to return, from 1 to 10.
                limits: Only include cars with sizes between these, in mm.
                car_number: Look up this one car instead.
            """
            cars = self.model.cars
            for limit in limits:
                cars = cars[cars[limit["size"]].between(limit["least_mm"], limit["most_mm"])]
            matching = len(cars)
            if car_number is not None:
                if car_number not in self.model.cars.index:
                    raise ValueError(f"car {car_number} was not simulated")
                cars = self.model.cars.loc[[car_number]]
            column = {"drag": "cd", "lift": "cl"}.get(sort_by, sort_by)
            cars = cars.sort_values(column, ascending=not highest_first)
            found = []
            for run, car in cars.head(min(max(how_many, 1), 10)).iterrows():
                shape = CarShape(**car[SIZES].astype(float))
                found.append(
                    {
                        "car": int(run),
                        "design": self.add(shape),
                        "simulated_drag": round(float(car["cd"]), 3),
                        "simulated_lift": round(float(car["cl"]), 3),
                        "sizes_mm": sizes_of(shape),
                    }
                )
            total = len(self.model.cars)
            return json.dumps({"cars_simulated": total, "cars_matching": matching, "cars": found})

        @beta_tool
        def look_up_results(topic: Literal["how far to trust the car model", "wing"]) -> str:
            """Look up the project's finished results.

            "how far to trust the car model" has how large its errors were on cars it had not seen.
            "wing" has the redesigned aircraft wing, checked by simulation, and how the AI search
            did against the adjoint method, the usual way to improve a wing.

            Args:
                topic: Which results.
            """
            return json.dumps(wing_results() if topic == "wing" else trust_results())

        @beta_tool
        def show_car(design: int) -> str:
            """Put a design on the person's screen, in 3D and on the sliders.

            Args:
                design: The number of the design.
            """
            self.get(design)
            self.shown = design
            return f"Design {design} is on the screen."

        return [predict_car, find_lower_drag, find_simulated_cars, look_up_results, show_car]


def sizes_of(shape):
    return {size: round(getattr(shape, size)) for size in SIZES}


def read(name):
    path = RESULTS / f"{name}.csv"
    if not path.exists():
        raise ValueError(f"the results in {path} are missing")
    return pd.read_csv(path)


def trust_results():
    drag = read("error_ranges").query("predicts == 'cd'").set_index("test")
    errors = read("simple_models").query("predicts == 'cd' and model == 'Smooth curve'")
    errors = errors.set_index("test")["typical_error"]
    return {
        "what_was_tested": "Each group of cars was hidden from the model, then predicted.",
        "ranges_aim_to_hold_the_simulated_drag": "90% of the time",
        "groups": [
            {
                "hidden_cars": test,
                "how_many": int(row["cars"]),
                "typical_drag_error": round(float(errors[test]), 4),
                "simulated_drag_inside_range_percent": round(100 * row["inside_range"]),
            }
            for test, row in drag.iterrows()
        ],
        "lesson": "Do not trust the ranges on cars with more drag than any in the training data.",
    }


def wing_results():
    checks = read("smart_search_wing").set_index("mesh")
    race = read("adjoint_comparison").groupby("method", sort=False)
    return {
        "wing": "An airliner-like wing at Mach 0.78, with the same lift before and after.",
        "units": "drag counts; 1 count is 0.0001 of drag coefficient",
        "left_out": "Friction. The savings are only on the rest of the drag.",
        "simulated_drag": [
            {
                "simulation": mesh,
                "plain_wing": round(row["plain_drag"], 1),
                "redesigned_wing": round(row["drag"], 1),
                "saving_percent": round(row["saving_percent"], 1),
            }
            for mesh, row in checks.iterrows()
        ],
        "ai_search_against_adjoint": [
            {
                "method": method,
                "starts_tried": len(rows),
                "starts_that_got_below_80_counts": int(rows["minutes_to_80"].notna().sum()),
                "best_drag_from_each_start": rows["best_drag"].round(1).tolist(),
                "computer_core_minutes_to_get_below_80_counts": [
                    "never" if pd.isna(minutes) else round(minutes)
                    for minutes in rows["minutes_to_80"]
                ],
            }
            for method, rows in race
        ],
        "how_to_compare_them": (
            "The two methods began from different wings, so never match them start by start, such "
            "as the first against the first. Compare the lists as a whole."
        ),
    }


# A minus sign only counts at the start of a number, so "0.17-0.22" is a range.
# Names such as SU2 and 3D are not numbers.
NUMBER = re.compile(
    r"(?<![\w.])[-\u2212]?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\d]|D\b)\s?(%|percent|per cent|mm\b|m\b)?"
)


def numbers_in(text):
    """Every number in some text as (as written, value, step of its last digit, unit)."""
    found = []
    for match in NUMBER.finditer(text):
        whole, decimals, unit = match.groups()
        value = float(whole.replace(",", "") + (decimals or ""))
        found.append((match[0].strip(), value, 10.0 ** -max(len(decimals or ".") - 1, 0), unit))
    return found


def check_numbers(answer, sources):
    """The numbers in an answer that are not in any of the sources, as they were written.

    A number passes if a source number rounds to it. Signs are ignored, because "12% lower" and
    -12 mean the same. Metres and mm, and shares and percentages, may be swapped.
    """
    known = [value for source in sources for _, value, _, _ in numbers_in(source)]
    missing = []
    for written, value, step, unit in numbers_in(answer):
        scales = [1]
        if unit in ("%", "percent", "per cent"):
            scales.append(100)
        elif unit == "m":
            scales.append(0.001)
        elif unit == "mm":
            scales.append(1000)
        if not any(abs(k * s - value) <= 0.5001 * step for k in known for s in scales):
            missing.append(written)
    return missing


class Conversation:
    """One chat with Claude. The history only ever grows, which the API relies on."""

    def __init__(self, model, client=None):
        self.bench = Workbench(model)
        self.client = client or anthropic.Anthropic()
        self.messages = []
        self.sources = []  # everything a number may come from
        self.usage = []

    def ask(self, question, shape):
        """Answer one message about the design on the screen."""
        start = len(self.messages), len(self.sources)
        self.bench.shown = None
        screen = {"design": self.bench.add(shape), "sizes_mm": sizes_of(shape)}
        self.say(f"On the screen: {json.dumps(screen)}\n\n{question}")
        steps = []
        try:
            text = self.run(steps)
            missing = first_missing = check_numbers(text, self.sources)
            if missing:
                # Not a source: these are the numbers that nothing backs up
                self.messages.append({"role": "user", "content": (
                    f"Automatic check: no tool returned {', '.join(missing)}. Write the answer "
                    "again using only numbers from the tools or from my message, and call a tool "
                    "if you need one. Do not mention this check."
                )})
                text = self.run(steps)
                missing = check_numbers(text, self.sources)
        except Exception:
            # Forget the unfinished message, so the next one starts from a complete history
            del self.messages[start[0]:], self.sources[start[1]:]
            raise
        shown = self.bench.shown
        return {
            "text": text,
            # The design to show, if Claude chose one
            "sizes": vars(self.bench.get(shown)) if shown else None,
            "unsupported": missing,
            "unsupported_at_first": first_missing,
            "steps": steps,
        }

    def say(self, text):
        self.messages.append({"role": "user", "content": text})
        self.sources.append(text)

    def run(self, steps):
        """Let Claude use tools until it has written an answer."""
        for _ in range(MOST_ROUNDS):
            reply = self.client.beta.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=INSTRUCTIONS,
                tools=[tool.to_dict() for tool in self.bench.tools.values()],
                messages=self.messages,
                output_config={"effort": "medium"},
                cache_control={"type": "ephemeral"},
                # If a safety filter wrongly stops a request, another Claude model answers it
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            self.usage.append(reply.usage)
            if reply.stop_reason == "refusal":
                raise Problem("Claude declined to answer that")
            if reply.stop_reason not in ("tool_use", "end_turn"):
                raise Problem("Claude's answer was cut short")
            self.messages.append({"role": "assistant", "content": reply.content})
            if reply.stop_reason == "end_turn":
                return "".join(block.text for block in reply.content if block.type == "text").strip()
            results = [self.use(block, steps) for block in reply.content if block.type == "tool_use"]
            self.messages.append({"role": "user", "content": results})
        raise Problem("Claude used too many steps without reaching an answer")

    def use(self, call, steps):
        """Run one tool, and hand any mistake back to Claude to put right."""
        result = {"type": "tool_result", "tool_use_id": call.id}
        try:
            tool = self.bench.tools.get(call.name)
            if tool is None:
                raise ValueError(f"there is no tool called {call.name}")
            result["content"] = tool.call(call.input)
        except ValueError as error:
            result |= {"content": f"Error: {error}", "is_error": True}
        steps.append({"tool": call.name, "input": call.input, "worked": "is_error" not in result})
        self.sources.append(result["content"])
        return result


def explain(error):
    """A message for the page when Claude cannot answer, or None if the mistake is in my code."""
    if isinstance(error, Problem):
        return str(error)
    if isinstance(error, anthropic.AuthenticationError):
        return "Claude did not accept your sign-in or API key"
    if isinstance(error, anthropic.RateLimitError):
        return "Claude is busy, so try again in a minute"
    if isinstance(error, anthropic.APIConnectionError):
        return "Claude could not be reached, so check your internet connection"
    if isinstance(error, anthropic.APIStatusError):
        return f"Claude sent back an error: {error.message}"
    if isinstance(error, TypeError) and "authentication" in str(error):
        return "the copilot needs an Anthropic API key or sign-in, and none was found"
    return None
