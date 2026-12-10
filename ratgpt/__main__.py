import argparse
from pathlib import Path

import gradio as gr

from .config import STEPS
from .data import DEFAULT
from .train import generate, train
from .view import animation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=STEPS)
    args = parser.parse_args()
    session = {}

    def fit(source, file, progress=gr.Progress()):
        if source == 'Upload' and not file:
            raise gr.Error('Choose a .txt or .md file')
        text = Path(file).read_text(encoding='utf-8-sig') if source == 'Upload' else DEFAULT
        model, corpus = train(text, args.steps, progress)
        session['model'], session['corpus'] = model, corpus
        return text, gr.update(interactive=True), '', ''

    def speak(prompt):
        if 'model' not in session:
            raise gr.Error('Train first')
        yield prompt, ''
        for text, ops, token in generate(session['model'], session['corpus'], prompt):
            yield text, animation(ops, token)

    with gr.Blocks(title='ratGPT') as app:
        gr.Markdown('# ratGPT')
        with gr.Row():
            source = gr.Radio(['Default', 'Upload'], value='Default', label='Corpus')
            file = gr.File(file_types=['.txt', '.md'], type='filepath', label='Upload', visible=False)
            fit_button = gr.Button('Train', variant='primary')
        corpus = gr.Textbox(value=DEFAULT, label='Training corpus', lines=7, max_lines=12, interactive=False)
        with gr.Row():
            prompt = gr.Textbox(label='Prompt', placeholder='the rat')
            speak_button = gr.Button('Generate', interactive=False)
        output = gr.Textbox(label='Output', lines=2, interactive=False)
        scene = gr.HTML()
        source.change(lambda s: gr.update(visible=s == 'Upload'), source, file)
        fit_button.click(fit, [source, file], [corpus, speak_button, output, scene], concurrency_id='model')
        speak_button.click(speak, prompt, [output, scene], concurrency_id='model')
        prompt.submit(speak, prompt, [output, scene], concurrency_id='model')
    app.queue().launch(inbrowser=True, share=False)


if __name__ == '__main__':
    main()
