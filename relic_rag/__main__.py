"""Project command line."""
import argparse
import json

from .common import METHODS


def main():
    parser = argparse.ArgumentParser(description='故宫文物问答实验')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('prepare', 'freeze', 'validate', 'tune', 'report'):
        commands.add_parser(name)
    idx = commands.add_parser('index')
    idx.add_argument('--scope', choices=('main', 'full'), default='main')
    idx.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    idx.add_argument('--batch-size', type=int, default=96)
    ask = commands.add_parser('ask')
    ask.add_argument('--question', required=True)
    ask.add_argument('--scope', choices=('main', 'full'), default='main')
    ask.add_argument('--method', choices=METHODS, default='hybrid')
    for name in ('experiment', 'judge', 'aggregate'):
        sub = commands.add_parser(name)
        sub.add_argument('--split', choices=('dev', 'test'), default='test')
        if name == 'experiment':
            sub.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
            sub.add_argument('--smoke', type=int)
    serve = commands.add_parser('serve')
    serve.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    command = args.command
    if command in ('prepare', 'freeze'):
        from . import data
        getattr(data, command)()
    elif command == 'validate':
        from .validate import validate
        validate()
    elif command in ('index', 'tune'):
        from . import retrieval
        if command == 'index':
            retrieval.build_index(args.scope, args.device, args.batch_size)
        else:
            retrieval.tune()
    elif command in ('ask', 'experiment'):
        from . import inference
        if command == 'ask':
            corpus = inference.Corpus(args.scope)
            model = inference.LocalModel('generator')
            output = inference.answer(model, corpus, args.question, args.method, inference.config_for_run())
            output['evidence'] = [corpus.by_id[pid] for pid in output['citations']]
            print(json.dumps(output, indent=2, ensure_ascii=False))
        else:
            if args.smoke and args.split != 'dev':
                parser.error('Smoke tests use the development split.')
            inference.experiment(args.split, args.methods, args.smoke, bool(args.smoke))
    elif command in ('judge', 'aggregate'):
        from . import evaluation
        getattr(evaluation, command)(args.split)
    elif command == 'report':
        from .report import report
        report()
    elif command == 'serve':
        import uvicorn
        uvicorn.run('relic_rag.web:app', host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
