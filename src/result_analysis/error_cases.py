"""Pick three misclassified test functions by a fixed rule.

  python src/result_analysis/error_cases.py
Rule: model = full-label CodeBERT of the controlled protocol (seed 0). Take the three most frequent (true, predicted)
error pairs with three different true classes. Inside each pair keep functions that the model read completely (at most
512 tokens), sort them by token length and row_id, and take the middle one. Output: results/controlled_experiments/.
The reading of the code is written by hand in error_analysis.md and is interpretation, not a label audit.
"""

import pandas as pd

import common
from training import sources

RUN = "controlled-codebert-fullsup-full-s0"


def select():
    rows = common.evaluation_rows(RUN)
    wrong = rows[rows.truth != rows.guess]
    pairs = wrong.groupby(["truth", "guess"]).size().sort_values(ascending=False, kind="stable")
    tokens = pd.read_csv(common.ROOT / "results" / "data_quality" / "function_token_lengths.csv").drop_duplicates("row_id").set_index("row_id").n_model_tokens
    chosen, used = [], set()
    for (truth, guess), number in pairs.items():
        if truth in used:
            continue
        part = wrong[(wrong.truth == truth) & (wrong.guess == guess)].assign(tokens=lambda t: tokens.reindex(t.row_id).to_numpy())
        part = part[part.tokens <= 512].sort_values(["tokens", "row_id"])
        if part.empty:
            continue
        row = part.iloc[len(part) // 2]
        chosen.append({"row_id": row.row_id, "true_cwe": truth, "predicted_cwe": guess, "pair_errors": int(number), "pair_errors_read_completely": len(part),
                       "model_tokens": int(row.tokens), "project": row.project, "test_errors": len(wrong), "test_functions": len(rows)})
        used.add(truth)
        if len(chosen) == 3:
            return pd.DataFrame(chosen)
    return pd.DataFrame(chosen)


if __name__ == "__main__":
    table = select()
    names = pd.read_csv(common.ROOT / "results" / "data_quality" / "cwe_label_dictionary.csv", keep_default_na=False).set_index("cwe").name
    functions = common.protocol("controlled").functions.set_index("row_id", drop=False)
    code = sources.codes_for(functions.loc[table.row_id].reset_index(drop=True))
    index = pd.read_csv(common.ROOT / "results" / "data_quality" / "vulnerable_function_index.csv", keep_default_na=False).set_index("row_id")
    table["commit_id"] = index.commit_id.reindex(table.row_id).to_numpy()
    table["all_dataset_cwes"] = index.cwes.reindex(table.row_id).to_numpy()
    table["true_name"] = names.reindex(table.true_cwe).to_numpy()
    table["predicted_name"] = names.reindex(table.predicted_cwe).to_numpy()
    table.to_csv(common.OUTPUT / "error_cases.csv", index=False)
    text = "\n\n".join(f"===== {r.row_id}  true {r.true_cwe} ({r.true_name})  predicted {r.predicted_cwe} ({r.predicted_name})  {r.project} {r.commit_id}\n{code[functions.code_id[r.row_id]]}" for r in table.itertuples())
    (common.OUTPUT / "error_cases_code.txt").write_text(text, encoding="utf-8")
    print(table.to_string(index=False))
    print(text)
