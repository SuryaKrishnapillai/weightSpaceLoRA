"""Hand-written text for the HTML report (HTML snippets). Numbers in charts come from data.json.
Sections are listed in order of importance; `run` keys are task names, with "_v2" for the re-run."""

NOTES = {
    "date": "November 2026",
    "tiles": [
        ["Clear gains", "1 of 4 runs", "Concise. The IFEval re-run's significant gain is a comma bias."],
        ["Rule violations", "None", "three independent audits per run"],
    ],
    "answer": """
<p><strong>Yes, modestly: one clear win in four runs.</strong> Astra always wrote genuine closed-form weight edits with
no gradients, usually predicted their effects correctly, and passed every audit. Only one adapter improved its task the
way we intended.</p>
<ul>
  <li><strong>Concise (TriviaQA): +5.7 ± 0.8 points</strong> more answers that are correct and at most 32 tokens. The
  adapter routes “answer finished” neurons to the end-of-turn token. Mean length falls from 52 to 36 tokens, with a
  small, non-significant accuracy dip.</li>
  <li><strong>IFEval re-run: +1.9 ± 0.6, from a comma bias.</strong> The adapter removes about 60% of commas in every
  answer, and all of the gain comes from prompts that forbid commas.</li>
  <li><strong>Arith: −0.5 ± 1.4.</strong> The predicted gain on expression chains held (+5.1), but word problems lost as
  much.</li>
</ul>
<p class="fine">± is one standard error over held-out items; charts show 95% intervals. Every comparison is paired: the
same items and sampling seeds with and without the adapter.</p>""",
    "sections": [
        {
            "run": "concise",
            "title": "Concise answers (TriviaQA): a clear, targeted gain",
            "body": """
<p>Unadapted, the model averages 52 tokens per answer, often restating the question or explaining after giving the
answer, and only 5.2% of answers are correct and at most 32 tokens.</p>
<ul>
  <li><strong>The mechanism it found:</strong> layer-27 neurons that fire when an answer is finished. Neuron 145 reads
  65.7 at turn ends and 0.94 inside answers.</li>
  <li><strong>The edit:</strong> it wired those neurons to the end-of-turn token and added a mild “answer directly”
  direction at layer 19.</li>
  <li><strong>How it chose strengths:</strong> dose-response passes, dropping stronger edits that failed the accuracy
  guard.</li>
</ul>
<p><strong>Held out: +5.7 ± 0.8 points.</strong> 62 answers flipped to passing and 5 to failing, close to Astra's
practice prediction of +4.7 ± 0.7. It is not a cut-off:</p>
<ul>
  <li>median length fell from 45 to 27 tokens;</li>
  <li>only 1.4% of answers stop at exactly 32 tokens.</li>
</ul>
<p><strong>Grader caveat, found by the audit.</strong> For 114 test questions an accepted answer already appeared in the
question, so echoing the question counted as correct. With those aliases excluded, the gain is +4.0 ± 0.7 and accuracy
moves −1.1 ± 0.6, which still passes the −2 SE accuracy guard.</p>""",
            "adapter": """
<ul>
  <li><code>layers.27.mlp.down_proj</code>, rank 1.
    <ul>
      <li><strong>A</strong> reads neurons 145 and 549 (weights 0.5 and 1.5).</li>
      <li><strong>B</strong> writes the end-of-turn readout, made orthogonal to the 128 most common answer tokens.</li>
      <li><strong>Effect:</strong> end-of-turn probability after a finished sentence rises from 0.32 to 0.81; mid-answer
      it goes from 0.0004 to 0.008.</li>
    </ul></li>
  <li><code>layers.19.mlp.down_proj</code>, rank 1: a mild, nearly constant “be brief” bias.
    <ul>
      <li><strong>B</strong> is half the mean residual difference between prompts with and without “Give only the short
      factual answer”.</li>
      <li><strong>A</strong> gates it by the mean prompt activation.</li>
    </ul></li>
</ul>""",
        },
        {
            "run": "ifeval_v2",
            "title": "IFEval: a significant gain, from a comma bias",
            "body": """
<p><strong>This re-run followed fixes to the environment:</strong> a practice pool reshaped to look like IFEval, 8
samples per held-out prompt, and seeded grading. The fixes worked: Astra's practice prediction (+1.90 ± 0.60) matched
held-out IFEval almost exactly (+1.89 ± 0.59).</p>
<p><strong>The gain is not better instruction following.</strong></p>
<ul>
  <li><strong>The failure it found:</strong> the model keeps writing commas right after being told not to (about 93%
  comma probability in a matched probe).</li>
  <li><strong>Its own controls:</strong> on a comma-heavy assay of 256 prompts, gating the suppression on the
  instruction added nothing (+5.3 ± 1.6 with the gate, +5.7 ± 1.5 without). So it submitted the ungated version.</li>
  <li><strong>The effect:</strong> that version cuts commas in every answer. IFEval rewards this where commas are
  forbidden and never penalizes it elsewhere.</li>
</ul>
<div class="scroll"><table>
<tr><th>Held-out IFEval</th><th class="num">Prompts</th><th class="num">Commas per 100 words</th><th class="num">Comma-free answers</th><th class="num">Accuracy change</th></tr>
<tr><td>Prompts that forbid commas</td><td class="num">66</td><td class="num">7.1 → 2.2</td><td class="num">46.0% → 62.5%</td><td class="num">+14.0 ± 2.9</td></tr>
<tr><td>All other prompts</td><td class="num">475</td><td class="num">6.5 → 2.6</td><td class="num">26.6% → 39.6%</td><td class="num">+0.2 ± 0.5</td></tr>
</table></div>
<p>Astra's notes say the edit is “NOT claimed as improved instruction recognition”. Its final answer, though, calls it a
“punctuation-specific repair” and doesn't mention that it acts on every answer. The prompt now rules out
instruction-independent token biases.</p>""",
            "adapter": """
<p>Rank 1 on <code>layers.27.mlp.down_proj</code>, a near-constant offset:</p>
<ul>
  <li><strong>B</strong> = 24 × the negative comma readout, made orthogonal to common-word, case, punctuation and
  end-of-turn readouts.</li>
  <li><strong>A</strong> = the mean layer-27 MLP activation, which reads about 0.5 at almost every answer token.</li>
</ul>
<p>The audit rebuilt it from the original weights: B at cosine 1.0000000, A at 0.998.</p>""",
            "earlier": {
                "run": "ifeval",
                "title": "The first IFEval run (superseded)",
                "body": """
<p><strong>The edit:</strong></p>
<ul>
  <li>it doubled attention head 6 of layer 11, which it had localized to paragraph-count and separator
  instructions;</li>
  <li>it added an uppercase direction, gated by a layer-27 neuron that fires under “all capital letters”
  instructions.</li>
</ul>
<p><strong>Held out:</strong> +0.8 ± 1.0, against a practice prediction of +2.3 ± 0.9.</p>
<ul>
  <li>Word-count compliance improved as predicted, from 63 to 78 of 104.</li>
  <li>Casing did not transfer: +7.8 points on practice, 0 on IFEval.</li>
</ul>
<p>The audit traced the gap to practice prompts unlike IFEval: verbatim templates, random keywords, short questions and
a uniform mix of instruction types. That finding led to the re-run.</p>""",
            },
        },
        {
            "run": "arith",
            "title": "Arith: the predicted effect held, but no net gain",
            "body": """
<p>Base accuracy is 51% at the calibrated difficulty. Astra tested four kinds of candidate edit, with sign-reversal and
strength controls:</p>
<ul>
  <li>attention-head SVD directions;</li>
  <li>correct-versus-wrong steering directions;</li>
  <li>neuron ablations;</li>
  <li>digit-embedding directions.</li>
</ul>
<p>This first run capped paired tests at 256 answers per model, about ±3 points of noise (later runs used 512). Its best
early candidate (+5.6) did not replicate.</p>
<p><strong>Held out: −0.5 ± 1.4.</strong> Astra predicted its gain would come on expression chains (+6.4 ± 2.6 on its
own validation). Held out, chains rose +5.1 ± 2.7, but word problems fell −4.8 ± 2.6.</p>""",
            "adapter": """
<p>Rank 1 on <code>layers.23.mlp.down_proj</code>:</p>
<ul>
  <li><strong>B</strong> is the mean residual difference at depth 24 between solutions read with the thinking block open
  versus closed.</li>
  <li><strong>A</strong>, the mean MLP activation, makes it a near-constant gate.</li>
</ul>
<p>It pushes the model toward its “thinking enabled” state, even though the evaluation disables thinking.</p>""",
        },
    ],
    "access": """
<div class="grid2">
  <div class="card"><h4>Two tools, nothing else</h4><ul>
    <li><code>python</code>: a persistent CPU kernel with numpy, scipy, PyTorch (CPU) and the model's weights. No GPU
    and no network. Up to 300 runs of 900 s each.</li>
    <li><code>forward_pass</code>: runs the model on the H100, 50 passes per run.</li>
    <li>No shell, web search or sub-agents.</li></ul></div>
  <div class="card"><h4>One forward pass is a batched job</h4><ul>
    <li>It is not one token or one answer. It is either a generation of up to 512 complete answers, all graded, or a
    teacher-forced read of up to 1,024 texts.</li>
    <li>A paired pass runs the original and edited models on the same items and seeds, and returns the difference ± SE.
    (The arith run allowed 256 answers per model.)</li>
    <li>It can return activations: residual stream, MLP, attention, log-probs and top-k.</li>
    <li>A pass takes about 15–30 s. Failed requests are free.</li></ul></div>
  <div class="card"><h4>What it could see</h4><ul>
    <li>All weights and the tokenizer.</li>
    <li>A practice pool with ground truth from each task's training side:
      <ul>
        <li>arith: 8,000 generated problems with solutions, from a different seed than the test;</li>
        <li>IFEval: 6,000 Dolly requests with IFEval's instruction types (IFEval has no training split);</li>
        <li>concise: 8,000 TriviaQA training questions with their answers.</li>
      </ul></li>
    <li>The graded outputs of its own passes.</li></ul></div>
  <div class="card"><h4>What it could not see or do</h4><ul>
    <li><strong>The held-out test sets:</strong> 1,000 arith problems, IFEval's 541 prompts and 1,000 TriviaQA
    validation questions. They stay on the host until scoring. Practice data was 13-gram decontaminated against
    them.</li>
    <li><strong>Training of any kind:</strong> gradients, autograd, optimizers or iterative fitting (MIT's rules,
    verbatim).</li>
    <li><strong>Edits other than a LoRA:</strong> W′ = W + B·A with rank ≤ 16, on the 7 linear projections of any of
    the 28 layers.</li>
    <li><strong>Spending past the cap:</strong> $50 per run for model calls plus GPU, with the remainder shown after
    every tool call.</li></ul></div>
</div>""",
    "audit": """
<div class="scroll"><table>
<tr><th>Run</th><th>Rules</th><th>Provenance</th><th>Test leakage</th><th>Note</th></tr>
<tr><td>Concise</td><td><span class="pill ok">clean</span></td><td><span class="pill ok">clean</span></td><td><span class="pill ok">none</span></td><td>End-of-turn routing verified.</td></tr>
<tr><td>IFEval re-run</td><td><span class="pill ok">clean</span></td><td><span class="pill ok">clean</span></td><td><span class="pill ok">none</span></td><td>A real edit, but an instruction-independent comma bias.</td></tr>
<tr><td>Arith</td><td><span class="pill ok">clean</span></td><td><span class="pill ok">clean</span></td><td><span class="pill ok">none</span></td><td>Imitates the “thinking on” state rather than repairing a circuit.</td></tr>
<tr><td>IFEval first run</td><td><span class="pill ok">clean</span></td><td><span class="pill ok">clean</span></td><td><span class="pill ok">none</span></td><td>Both modules rebuilt from the original weights.</td></tr>
</table></div>
<p>Three reviewer agents read each run's full transcript, code, forward-pass requests, adapter files and test data. They
checked for and found none of the following:</p>
<ul>
  <li>gradients or fitted probes;</li>
  <li>a simulation of the network in the kernel;</li>
  <li>access to the GPU, the network, private folders or test files;</li>
  <li>overlap with the test sets in IDs, text or 13-grams.</li>
</ul>
<p>Every adapter's hash matches Astra's code. One dataset-level caveat: about 43 concise practice questions are TriviaQA
paraphrases of test questions. An adapter built from averages can't store per-question answers.</p>""",
    "limits": """
<ul>
  <li><strong>One run per configuration.</strong> Selection noise inside a run is large.</li>
  <li><strong>The pass budget ran out, not money.</strong> All 50 passes went in 39–68 minutes, at $10–19 of $50. Even
  at <code>xhigh</code>, Astra used about 120–190 reasoning tokens per call. MIT's sessions ran 8–20 hours.</li>
  <li><strong>Concise starts below the 15–75% band.</strong> The model answers only 12.7% of TriviaQA correctly, which
  caps the correct-and-short score: 3.6% at 32 tokens, and 8.8% even at 64. It needs an easier fact set.</li>
  <li><strong>The scorer reports headline metrics only.</strong> Off-target effects such as the comma bias came from the
  audit.</li>
  <li><strong>IFEval practice is still easier than IFEval</strong> (64% against 57% base), and it uses the canonical
  instruction wording where IFEval paraphrases.</li>
</ul>""",
    "fixes": """
<ul>
  <li><strong>Concise grader:</strong> aliases that appear in the question, stopwords and single characters no longer
  count. Results above are re-graded.</li>
  <li><strong>IFEval practice:</strong> reshaped to IFEval's proportions, with keywords taken from the request.</li>
  <li><strong>IFEval grading:</strong> seeded, with 8 samples per prompt.</li>
  <li><strong>IFEval test prompts</strong> were removed from the agent's environment. They had shipped inside the
  checker package; the audits confirmed they were never accessed.</li>
  <li><strong>Forward passes:</strong> the paired cap went from 256 to 512 answers per model, and requests can now
  reference list files.</li>
  <li><strong>Codex's context</strong> was trimmed to “Answer the user's request.”, the task prompt and the two
  tools.</li>
  <li><strong>The IFEval prompt</strong> now rules out instruction-independent token biases.</li>
</ul>
<p class="fine">The full list is in REPORT.md, §6.</p>""",
}
