"""NCU native wide CSV: preserve cells, remove only process/host identifiers."""
import csv
import io

REMOVED_COLUMNS = ('Process ID', 'Process Name', 'Host Name')

def raw_ncu_packet(text):
    rows = list(csv.reader(io.StringIO(text.lstrip('\ufeff'))))
    start = next((i for i, row in enumerate(rows)
                  if 'ID' in row and 'Kernel Name' in row and any('__' in c for c in row)), None)
    if start is None:
        raise ValueError('NCU raw CSV header not found')
    header = rows[start]
    if len(header) != len(set(header)):
        raise ValueError('Duplicate raw CSV columns')
    body = [r for r in rows[start+1:] if r]
    if not body or any(len(r) != len(header) for r in body):
        raise ValueError('Malformed raw CSV row')
    # Native raw export has a units row before launch rows. Reject, do not guess.
    ident = header.index('ID')
    if body[0][ident] or any(not r[ident].isdigit() for r in body[1:]):
        raise ValueError('Expected units row followed by launch rows')
    keep = [i for i, c in enumerate(header) if c not in REMOVED_COLUMNS]
    out = io.StringIO(newline='')
    writer = csv.writer(out, lineterminator='\n', quoting=csv.QUOTE_ALL)
    writer.writerows([[r[i] for i in keep] for r in [header, *body]])
    return out.getvalue(), {'launch_rows': len(body)-1,
        'original_columns': len(header), 'delivered_columns': len(keep),
        'metric_columns': sum('__' in c for c in header),
        'removed_columns': [c for c in header if c in REMOVED_COLUMNS]}

def prepare_profile(text, max_bytes):
    data, meta = raw_ncu_packet(text)
    size = len(data.encode('utf8'))
    return {'status': 'oversize_withheld' if size > max_bytes else
            'collected' if meta['launch_rows'] else 'empty_metrics',
            'metrics': [], 'raw_csv': '' if size > max_bytes else data,
            'raw_export': {**meta, 'bytes': size, 'max_bytes': max_bytes}}

def raw_information_packet(profile):
    return {'profile_status': profile['status'],
        'collection_policy': 'same collection policy in all arms; up to 64 launches; no NCU recommendations',
        'format': 'ncu_raw_csv', 'data': profile.get('raw_csv', ''),
        'export_policy': 'NCU --page raw --csv; all metric cells and units preserved; only Process ID/Process Name/Host Name removed; no numeric filter or rounding'}
