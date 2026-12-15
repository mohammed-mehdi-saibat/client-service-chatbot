from pathlib import Path

import streamlit as st

from customer_support.human_review import Review, complete

REVIEW_DIR = Path("artifacts/human-review")


def save(review, identifier, field, key):
    review.save(identifier, field, st.session_state[key])


def show_response(review, row, rating, locked):
    identifier = int(row["review_id"])
    st.subheader(f"Response {identifier}")
    st.code(row["candidate"], language=None, wrap_lines=True)
    for field, label, options in (("relevance", "Relevance", (0, 1, 2)),
                                  ("correctness", "Correctness", (0, 1, 2)),
                                  ("hallucination", "Hallucination", ("yes", "no", "unclear"))):
        key = f"{identifier}-{field}"
        selected = rating.get(field)
        st.radio(label, options, index=options.index(selected) if selected in options else None,
                 key=key, horizontal=True, disabled=locked, on_change=save,
                 args=(review, identifier, field, key))
    for field, label in (("evidence", "Unsupported claim and rationale (required for yes or unclear)"),
                         ("comments", "Comments")):
        key = f"{identifier}-{field}"
        st.text_area(label, value=rating.get(field) or "", key=key, disabled=locked,
                     on_change=save, args=(review, identifier, field, key))


def main():
    st.set_page_config(page_title="Blinded support review", layout="wide")
    st.title("Blinded support review")
    try:
        review = Review(REVIEW_DIR / "worksheet.csv", REVIEW_DIR / "ratings.sqlite3")
    except (OSError, ValueError) as error:
        st.error(str(error))
        return
    state, ratings = review.snapshot()
    groups = list(review.groups.items())
    position = state["position"]
    locked = bool(state["locked"])
    completed = {identifier for identifier in review.ids if complete(ratings.get(identifier, {}))}
    done = sum(all(int(row["review_id"]) in completed for row in rows) for _, rows in groups)
    st.progress(len(completed) / len(review.ids),
                text=f"{done}/{len(groups)} requests · {len(completed)}/{len(review.ids)} responses rated")
    with st.expander("Rating rubric"):
        st.markdown("**Relevance** — 0 off-topic, 1 addresses part, 2 addresses the full request.\n\n"
                    "**Correctness** — 0 wrong or misleading, 1 partly correct or missing a material step, "
                    "2 correct and actionable given the available information.\n\n"
                    "**Hallucination** — yes for unsupported claims, actions or guarantees, no if absent, "
                    "unclear if evidence is insufficient. Record the exact claim and rationale.")
    previous, current, following = st.columns([1, 2, 1])
    previous.button("Previous", disabled=position == 0, on_click=review.move, args=(position - 1,))
    current.write(f"Request {position + 1} of {len(groups)}")
    following.button("Next", disabled=position == len(groups) - 1, on_click=review.move, args=(position + 1,))
    if locked:
        st.success("Review locked. Use the separate aggregate command to summarize by model.")
    else:
        st.caption("Ratings save on selection. Notes save when you leave the field or press Ctrl+Enter.")
        if len(completed) == len(review.ids):
            confirmed = st.checkbox("I’m ready to lock all ratings and notes")
            st.button("Lock review", disabled=not confirmed, on_click=review.lock)
    (category, request), responses = groups[position]
    st.subheader(category)
    st.code(request, language=None, wrap_lines=True)
    with st.expander("Reference response", expanded=True):
        st.code(responses[0]["reference"], language=None, wrap_lines=True)
    for column, row in zip(st.columns(3), responses, strict=True):
        with column:
            show_response(review, row, ratings.get(int(row["review_id"]), {}), locked)


if __name__ == "__main__":
    main()
