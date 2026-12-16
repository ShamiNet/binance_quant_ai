"""Conservative promotion gate; never equates inactivity with improved accuracy."""
def promotion(report):
    folds=report['folds'];details={}
    for key in ['pullback_v2','breakout_v2']:
        rows=[f['results'][key] for f in folds];base=[f['results']['baseline_v1'] for f in folds]
        tests={'sufficient_sample':sum(r['trades'] for r in rows)>=30 and all(r['trades']>=10 for r in rows),
               'positive_all_periods':all(r['net_usdt']>0 for r in rows),
               'higher_total_net':sum(r['net_usdt'] for r in rows)>sum(r['net_usdt'] for r in base),
               'no_worse_drawdown':all(r['max_drawdown_pct']<=b['max_drawdown_pct']+1e-9 for r,b in zip(rows,base)),
               'no_lower_win_rate':sum(r['wins'] for r in rows)/max(1,sum(r['trades'] for r in rows))>=sum(r['wins'] for r in base)/max(1,sum(r['trades'] for r in base))}
        details[key]={'eligible':all(tests.values()),'checks':tests}
    eligible=[k for k,v in details.items() if v['eligible']]
    return dict(eligible=eligible,details=details,minimum_total_trades=30,minimum_per_period=10,
        message='لم تثبت أفضلية كافية؛ تبقى الحالية دون تغيير، والنسخ المطورة للمقارنة فقط.' if not eligible else 'مرشح اجتاز المقارنة؛ يلزم تحقق مستقل من سلامة التنفيذ قبل الاستبدال.')
