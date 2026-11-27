"""Content-independent first-round segmentation from observed player transitions."""
import json
from pathlib import Path
import wave


VERSION='observed-player-events-v1'


def player_window(rows,name,successor=None,end_confirmation=None,recorded_tail=None):
    active=[i for i,row in enumerate(rows) if row.get('readings',{}).get(name,{}).get('state')=='active']
    if not active:raise ValueError(f'{name}: 未观察到开始播放。')
    first_index=active[0];first=rows[first_index];first_time=first['audio_seconds']
    durations={row.get('readings',{}).get(name,{}).get('total') for row in rows}
    durations.discard(None)
    if len(durations)!=1:raise ValueError(f'{name}: 总时长未确认或不一致。')
    total=durations.pop()
    prior=[row for row in rows[:first_index] if 0<first_time-row['audio_seconds']<=1.5
           and row.get('readings',{}).get(name,{}).get('state')=='idle'
           and row['readings'][name].get('current') in (0,total)]
    start_value=first['readings'][name].get('current')
    start_evidence='observed_origin'
    recovered_start_interval=None
    delayed_origin_complete=False
    zeros=[]
    if start_value is None:
        # The pause icon often arrives before readable digits. Establish the
        # start from the actual stopped/locked -> active transition AND two
        # progressing timer samples on that same clock, never from None=0.
        before=[row for row in rows[:first_index] if 0<first_time-row['audio_seconds']<=3
                and row.get('readings',{}).get(name,{}).get('state') in ('idle','locked')
                and (row['readings'][name].get('state')=='locked' or
                     row['readings'][name].get('current') in (0,total))]
        # A compressed play glyph can be unknown while its literal 0/total
        # timer is clear. Accept that origin only immediately before the pause
        # glyph, with no competing player active. Advancing clocks below and
        # all end/PCM boundary checks still have to corroborate the full play.
        uncertain_origin=[row for row in rows[:first_index] if
            0<first_time-row['audio_seconds']<=.75
            and row.get('readings',{}).get(name,{}).get('state')=='unknown'
            and row['readings'][name].get('current')==0
            and row['readings'][name].get('total')==total
            and all(value.get('state') in ('idle','locked')
                    for key,value in row.get('readings',{}).items() if key!=name)]
        if not before:before=uncertain_origin
        numeric_start=[row for row in rows[first_index:] if
            row['audio_seconds']-first_time<=min(total+1.25,8) and
            row.get('readings',{}).get(name,{}).get('state')=='active' and
            row['readings'][name].get('total')==total and
            row['readings'][name].get('current') is not None]
        # Repeated OCR of a stale second is not another origin measurement.
        # Use its first observation; otherwise a short frozen digit shifts the
        # inferred origin despite later advancing clocks agreeing with it.
        first_seconds={}
        for row in numeric_start:
            first_seconds.setdefault(row['readings'][name]['current'],row)
        clocks=[row['audio_seconds']-row['readings'][name]['current']
                for row in first_seconds.values()]
        # A late false zero must not invalidate an otherwise measured origin.
        # Keep all samples for the continuous-play/reset checks below; only
        # the origin clock may omit this digit, with three agreeing nonzero
        # seconds and a directly observed stopped -> active transition.
        nonzero=[r['audio_seconds']-second for second,r in first_seconds.items() if second>0]
        zero=first_seconds.get(0)
        if (before and zero and len(nonzero)>=3
                and zero['audio_seconds']-first_time>2
                and max(nonzero)-min(nonzero)<=1.25
                and before[-1]['audio_seconds']-1<=min(nonzero)
                and max(nonzero)<=first_time+1.25):
            clocks=nonzero
        # Sequential autoplay can expose the idle/play glyph while all timer
        # digits are unreadable. Require the preceding player's actual end
        # transition, two idle frames, and three advancing readings whose
        # independent clock agrees with that transition. PCM boundaries are
        # still checked below; an isolated idle glyph never supplies an origin.
        if not before and name in ('A','B'):
            previous='Input' if name=='A' else 'A'
            idle=[r for r in rows[:first_index] if 0<first_time-r['audio_seconds']<=1.5
                  and r.get('readings',{}).get(name,{}).get('state')=='idle'
                  and r['readings'][name].get('current') is None]
            ended=[r for r in rows[:first_index] if 0<first_time-r['audio_seconds']<=1.5
                   and r.get('readings',{}).get(previous,{}).get('state')=='active'
                   and r['readings'][previous].get('current') is not None
                   and r['readings'][previous].get('total') is not None
                   and r['readings'][previous]['current']>=r['readings'][previous]['total']-1]
            transition=bool(ended and first.get('readings',{}).get(previous,{}).get('state')=='idle')
            if (len(idle)>=2 and transition and len(clocks)>=3
                    and len({r['readings'][name]['current'] for r in numeric_start})>=3
                    and max(clocks)-min(clocks)<=1.25
                    and first_time-1<=min(clocks)<=max(clocks)<=first_time+1):
                before=idle
        if (not before or len(clocks)<2 or len({row['readings'][name]['current'] for row in numeric_start})<2
                or max(clocks)-min(clocks)>1.75
                or not before[-1]['audio_seconds']-1<=min(clocks)<=first_time+1.25
                or max(clocks)>first_time+1.25):
            raise ValueError(f'{name}: 没有确认从开头播放。')
        prior=before
        start_evidence=('literal_zero_and_progress_clock' if before==uncertain_origin
                        else 'stopped_transition_and_progress_clock')
    elif start_value not in (0,1,2):
        # Autoplay may switch the icon before clearing the previous end timer.
        zeros=[row for row in rows[first_index+1:] if 0<row['audio_seconds']-first_time<=1.25
               and row.get('readings',{}).get(name,{}).get('state')=='active'
               and row['readings'][name].get('current')==0]
        later_progress=[row for row in rows[first_index+1:] if
                        1.25<row['audio_seconds']-first_time<=min(total+1,6)
                        and row.get('readings',{}).get(name,{}).get('state')=='active'
                        and row['readings'][name].get('current') is not None
                        and 1<=row['readings'][name]['current']<=total
                        and abs(row['audio_seconds']-first_time-row['readings'][name]['current'])<=1.25]
        reset_with_clock=bool(zeros and len(later_progress)>=2 and
                              len({row['readings'][name]['current'] for row in later_progress})>=2)
        if start_value!=total or not (len(zeros)>=2 or reset_with_clock):
            # A bounded OCR gap can miss seconds 0..2. Require a directly
            # observed stopped origin and a progressing, consistent clock;
            # elapsed time alone or a mid-play recording cannot authorize it.
            origins=[row for row in rows[:first_index] if
                0<first_time-row['audio_seconds']<=4 and
                row.get('readings',{}).get(name,{}).get('state') in ('idle','locked') and
                (row['readings'][name].get('state')=='locked' or row['readings'][name].get('current')==0)]
            progress=[row for row in rows[first_index:] if
                0<=row['audio_seconds']-first_time<=min(total,5) and
                row.get('readings',{}).get(name,{}).get('state')=='active' and
                row['readings'][name].get('total')==total and
                row['readings'][name].get('current') is not None]
            clocks=[row['audio_seconds']-row['readings'][name]['current'] for row in progress]
            valid=(3<=start_value<=4 and start_value<total and origins and len(clocks)>=3 and
                len({row['readings'][name]['current'] for row in progress})>=3 and
                max(clocks)-min(clocks)<=1.25 and
                origins[-1]['audio_seconds']-.25<=min(clocks) and
                max(clocks)<=origins[-1]['audio_seconds']+1.75)
            if not valid and successor is None and 3<=start_value<=4 and total<=10:
                # Short last clips may have only two readable clocks across
                # an OCR stall. Require a LOCKED origin, independent saved
                # completion, two literal stopped ends and a consistent clock.
                locked=[r for r in rows[:first_index] if
                    0<first_time-r['audio_seconds']<=5.25 and
                    r.get('readings',{}).get(name,{}).get('state')=='locked']
                advancing=[r for r in rows[first_index:] if
                    0<=r['audio_seconds']-first_time<=6 and
                    r.get('readings',{}).get(name,{}).get('state')=='active' and
                    r['readings'][name].get('total')==total and
                    r['readings'][name].get('current') is not None]
                clock=[r['audio_seconds']-r['readings'][name]['current'] for r in advancing]
                stopped=[r for r in rows[active[-1]+1:] if
                    r.get('readings',{}).get(name,{}).get('state')=='idle' and
                    r['readings'][name].get('current')==r['readings'][name].get('total')==total]
                saved=(end_confirmation or {}).get('readings',{}).get(name,{})
                valid=bool(locked and len(clock)>=2 and len(stopped)>=2
                    and advancing[-1]['readings'][name]['current']>start_value
                    and max(clock)-min(clock)<=1.25
                    and locked[-1]['audio_seconds']-.25<=min(clock)
                    and max(clock)<=locked[-1]['audio_seconds']+1.75
                    and saved.get('state')=='idle' and saved.get('current')==saved.get('total')==total
                    and 0<stopped[1]['audio_seconds']-stopped[0]['audio_seconds']<=4
                    and 0<=end_confirmation['audio_seconds']-stopped[1]['audio_seconds']<=4
                    and total-start_value-.75<=stopped[0]['audio_seconds']-first_time<=total-start_value+1.75)
                if valid:
                    origins=locked;clocks=clock;delayed_origin_complete=True
            if not valid:raise ValueError(f'{name}: 没有确认从开头播放。')
            recovered_start_interval=[max(origins[-1]['audio_seconds'],min(clocks)-1),max(clocks)]
            prior=origins
            start_evidence='observed_origin_and_delayed_progress_clock'
    end_index=None;end_evidence=None
    for index in range(first_index+1,len(rows)):
        row=rows[index];reading=row.get('readings',{}).get(name,{})
        if reading.get('state')!='idle':continue
        complete=reading.get('current')==total and reading.get('total')==total
        following=row.get('readings',{}).get(successor,{}) if successor else {}
        next_active=following.get('state')=='active'
        near_end=any(value.get('readings',{}).get(name,{}).get('current') is not None
                     and value['readings'][name]['current']>=total-1
                     for value in rows[first_index:index])
        reset_complete=(reading.get('current')==0 and near_end and next_active
                        and row['audio_seconds']-first_time>=total-(start_value or 0)-.75)
        # A missing timer can be corroborated by actual sequential playback,
        # but an explicit partial position can never mean completion.
        missing_complete=(reading.get('current') is None and next_active
                          and row['audio_seconds']-first_time>=total-.75)
        confirmed=(end_confirmation or {}).get('readings',{}).get(name,{})
        frame_complete=(confirmed.get('state')=='idle' and confirmed.get('current')==total
                        and confirmed.get('total')==total and near_end and next_active
                        and total-.75<=row['audio_seconds']-first_time<=total+3)
        # Remote compression repeatedly turns 29 into 20 (19 into 10).
        # A partial idle digit alone remains a pause. A recent near-end
        # sample, full elapsed duration and sustained successor playback
        # independently corroborate a sequential end; PCM lengths still
        # gate acceptance in segment_observed below.
        recent_end=any(value.get('readings',{}).get(name,{}).get('state')=='active'
                       and value['readings'][name].get('current') is not None
                       and value['readings'][name]['current']>=total-1
                       and 0<row['audio_seconds']-value['audio_seconds']<=3
                       for value in rows[first_index:index])
        successor_confirmed=any(0<later['audio_seconds']-row['audio_seconds']<=3
                                and later.get('readings',{}).get(successor,{}).get('state')=='active'
                                and later.get('readings',{}).get(name,{}).get('state')=='idle'
                                for later in rows[index+1:]) if successor else False
        transition_complete=(next_active and successor_confirmed and recent_end
                             and total-.75<=row['audio_seconds']-first_time<=total+3)
        # The last active digits can disappear before the transition. Use
        # progressing near-end readings on the original clock, never an
        # arbitrary stopped partial value, with sustained successor playback.
        end_progress=[v for v in rows[first_index:index] if
            0<row['audio_seconds']-v['audio_seconds']<=4 and
            v.get('readings',{}).get(name,{}).get('state')=='active' and
            v['readings'][name].get('current') is not None and
            total-3<=v['readings'][name]['current']<=total and
            abs(v['audio_seconds']-first_time-v['readings'][name]['current'])<=1.5]
        missing_last_active=rows[index-1].get('readings',{}).get(name,{}).get('state')=='active' and rows[index-1]['readings'][name].get('current') is None
        transition_complete|=(next_active and successor_confirmed and total>=6 and missing_last_active
            and len({v['readings'][name]['current'] for v in end_progress})>=2
            and any(v['readings'][name]['current']>=total-2 for v in end_progress)
            and total-.75<=row['audio_seconds']-first_time<=total+3)
        # A compressed terminal digit (19 -> 10) must not postpone the
        # predecessor's end to a later missing-text frame. Corroborate the
        # first idle transition with progressing clocks on BOTH players;
        # elapsed time is measured from the original active clock, not the
        # delayed first OCR observation. PCM boundary/length gates still apply.
        original_clock=[v['audio_seconds']-v['readings'][name]['current']
            for v in rows[first_index:index]
            if v.get('readings',{}).get(name,{}).get('state')=='active'
            and v['readings'][name].get('total')==total
            and v['readings'][name].get('current') is not None
            and total-4<=v['readings'][name]['current']<=total]
        next_progress=[v for v in rows[index:] if successor
            and 0<=v['audio_seconds']-row['audio_seconds']<=6
            and v.get('readings',{}).get(successor,{}).get('state')=='active'
            and v['readings'][successor].get('current') is not None
            and v.get('readings',{}).get(name,{}).get('state')=='idle']
        next_clocks=[v['audio_seconds']-v['readings'][successor]['current'] for v in next_progress]
        clock_transition=(next_active and total>=6 and following.get('current') in (0,1)
            and len(original_clock)>=2 and max(original_clock)-min(original_clock)<=1.5
            and len(next_clocks)>=2
            and len({v['readings'][successor]['current'] for v in next_progress})>=2
            and next_progress[-1]['readings'][successor]['current']>next_progress[0]['readings'][successor]['current']
            and max(next_clocks)-min(next_clocks)<=1.25
            and abs((min(next_clocks)+max(next_clocks))/2
                    -(min(original_clock)+max(original_clock))/2-total)<=1.75)
        transition_complete|=clock_transition
        if next_active and (complete or missing_complete or reset_complete or frame_complete or transition_complete):
            end_index=index
            end_evidence=('near_end_and_sustained_successor' if transition_complete and not (complete or missing_complete or reset_complete or frame_complete)
                          else 'saved_end_frame_and_successor_active' if frame_complete and not (complete or reset_complete or missing_complete)
                          else 'idle_reset_and_successor_active' if reset_complete else 'idle_and_successor_active')
            break
        if complete:
            confirmations=[later for later in rows[index+1:] if
                0<later['audio_seconds']-row['audio_seconds']<=4
                and later.get('readings',{}).get(name,{}).get('state')=='idle'
                and later['readings'][name].get('current')==total
                and later['readings'][name].get('total')==total]
            if confirmations:
                end_index=index;end_evidence='two_idle_completed_samples';break
        # The retained frame is from this exact attempt, hash-bound to its
        # journal and PCM. It can confirm a terminal digit the live OCR lost;
        # it cannot replace missing near-end progress or stopped observations.
        zero_repaint=(reading.get('current')==0 and reading.get('total')==total
                      and near_end and total-.75<=row['audio_seconds']-first_time<=total+1.75
                      and 0<row['audio_seconds']-rows[active[-1]]['audio_seconds']<=4)
        if (successor is None and confirmed.get('state')=='idle' and confirmed.get('current')==total
                and confirmed.get('total')==total and near_end
                and total-.75<=row['audio_seconds']-first_time<=total+1.75
                # Use the same bounded repaint interval as the second idle
                # sample below; the saved screenshot follows that sample.
                and 0<=end_confirmation['audio_seconds']-row['audio_seconds']<=(8 if zero_repaint else 1.75)):
            idle=[later for later in rows[index+1:] if
                  0<later['audio_seconds']-row['audio_seconds']<=(4 if zero_repaint else 1.75)
                  and later.get('readings',{}).get(name,{}).get('state')=='idle'
                  and (not zero_repaint or later['readings'][name].get('current')==0
                       and later['readings'][name].get('total')==total)]
            if idle and (end_confirmation['audio_seconds']-row['audio_seconds']<=1.75 or
                         zero_repaint and idle[-1]['audio_seconds']-row['audio_seconds']>1.75
                         and 0<=end_confirmation['audio_seconds']-idle[-1]['audio_seconds']<=4):
                end_index=index;end_evidence='saved_end_frame_and_two_idle_samples';break
    if end_index is None and successor is None and end_confirmation:
        confirmed=end_confirmation.get('readings',{}).get(name,{})
        stopped=[i for i in range(first_index+1,len(rows)) if
            rows[i].get('readings',{}).get(name,{}).get('state')=='idle' and
            rows[i]['readings'][name].get('current') is None]
        late_progress=[r for r in rows[first_index:] if
            r.get('readings',{}).get(name,{}).get('state')=='active' and
            r['readings'][name].get('current') is not None and r['readings'][name]['current']>=total-1]
        if not late_progress or len(late_progress)<2:
            # Missing final timer digits still need literal progressing near-end
            # samples, a consistent clock and an independently completed frame.
            progress=[r for r in rows[first_index:] if
                r.get('readings',{}).get(name,{}).get('state')=='active' and
                r['readings'][name].get('current') is not None and
                total-4<=r['readings'][name]['current']<=total]
            clocks=[r['audio_seconds']-r['readings'][name]['current'] for r in progress]
            last_active=rows[active[-1]]['readings'][name]
            if (total>=6 and len(clocks)>=2 and len({r['readings'][name]['current'] for r in progress})>=2
                    and max(r['readings'][name]['current'] for r in progress)>=total-2
                    and max(clocks)-min(clocks)<=1.25
                    and all(abs(c-first_time)<=1.5 for c in clocks)
                    and (last_active.get('current') is None or
                         last_active.get('current',-1)>=total-1)):
                late_progress=progress
        # OCR can block across the last seconds. The retained frame must
        # independently show literal completion; require advancing digits on
        # the original clock and a bounded active -> two-idle transition.
        if not late_progress or len(late_progress)<2:
            progress=[r for r in rows[first_index:] if
                r.get('readings',{}).get(name,{}).get('state')=='active' and
                r['readings'][name].get('current') is not None and
                total-5<=r['readings'][name]['current']<=total]
            clocks=[r['audio_seconds']-r['readings'][name]['current'] for r in progress]
            if (total>=6 and len(set(r['readings'][name]['current'] for r in progress))>=2
                    and max(r['readings'][name]['current'] for r in progress)>=total-3
                    and max(clocks)-min(clocks)<=1.25
                    and all(abs(c-first_time)<=1.5 for c in clocks)
                    and (rows[active[-1]]['readings'][name].get('current') is None or
                         # One terminal 0 can be compressed 8/9. A sustained
                         # reset is still rejected; the independent end frame,
                         # two idle samples and full PCM remain mandatory.
                         rows[active[-1]]['readings'][name].get('current')==0 and
                         sum(r['readings'][name].get('current')==0 for r in
                             rows[rows.index(progress[-1])+1:] if
                             r.get('readings',{}).get(name,{}).get('state')=='active')==1)
                    and 0<rows[active[-1]]['audio_seconds']-progress[-1]['audio_seconds']<=2
                    and stopped and 0<rows[stopped[0]]['audio_seconds']-rows[active[-1]]['audio_seconds']<=4):
                late_progress=progress+[rows[active[-1]]]
        # The pause glyph can remain observable after the final numeric OCR.
        # Keep that bounded last-active observation in the end chain instead
        # of measuring the idle gap from the older numeric sample alone.
        # This still requires progressing digits, literal saved completion,
        # two stopped samples and all downstream PCM duration/boundary gates.
        last_active_row=rows[active[-1]]
        if (len(late_progress)>=2 and last_active_row['readings'][name].get('current') is None
                and 0<last_active_row['audio_seconds']-late_progress[-1]['audio_seconds']<=2):
            late_progress=late_progress+[last_active_row]
        if (confirmed.get('state')=='idle' and confirmed.get('current')==confirmed.get('total')==total
                and len(stopped)>=2 and len(late_progress)>=2):
            a,b=stopped[-2:]
            if (0<rows[b]['audio_seconds']-rows[a]['audio_seconds']<=4
                    and total-.75<=rows[a]['audio_seconds']-first_time<=total+3.25
                    and 0<=end_confirmation['audio_seconds']-rows[b]['audio_seconds']<=4
                    and 0<rows[a]['audio_seconds']-late_progress[-1]['audio_seconds']<=4):
                end_index=a;end_evidence='saved_end_frame_and_two_idle_samples'
    if end_index is None and successor is None and recorded_tail is not None:
        end_index=recorded_tail['end_index']
        end_evidence='near_end_clock_and_recorded_terminal_silence'
    if end_index is None:raise ValueError(f'{name}: 尚未观察到完整结束。')
    samples=rows[first_index:end_index]
    own_active=[row for row in samples if row.get('readings',{}).get(name,{}).get('state')=='active']
    short_clock=(total<=4 and len(own_active)>=2 and start_value in (0,1)
                 and len({r['readings'][name].get('current') for r in own_active if r['readings'][name].get('current') is not None})>=2
                 and any((r['readings'][name].get('current') or 0)>=total-1 for r in own_active)
                 and rows[end_index]['audio_seconds']-first_time>=total-1.25)
    sparse_short_clock=(total<=3 and len(own_active)==1 and start_value in (0,1)
        and (end_confirmation or {}).get('readings',{}).get(name,{}).get('state')=='idle'
        and (end_confirmation or {})['readings'][name].get('current')==total
        and (end_confirmation or {})['readings'][name].get('total')==total
        and total-1.25<=rows[end_index]['audio_seconds']-first_time<=total+1.75
        and end_evidence in ('idle_and_successor_active','two_idle_completed_samples',
                             'saved_end_frame_and_two_idle_samples'))
    # Sparse OCR is not sparse recording. A longer clip can have only three
    # active frames when recognition blocks for seconds. Corroborate two
    # advancing literal readings on one clock, stopped origin, and two
    # complete idle frames; audio boundaries/lengths remain mandatory below.
    numeric_clock=[row for row in own_active if row['readings'][name].get('current') is not None
                   and start_value is not None and row['readings'][name]['current']>=start_value]
    clocks=[row['audio_seconds']-row['readings'][name]['current'] for row in numeric_clock]
    gaps=[b['audio_seconds']-a['audio_seconds'] for a,b in zip(rows[first_index:end_index+1],rows[first_index+1:end_index+1])]
    sparse_progress_clock=(total>3 and len(own_active)>=3 and start_value in (0,1,2)
        and first_index>0 and rows[first_index-1].get('readings',{}).get(name,{}).get('state') in ('idle','locked')
        and 0<first_time-rows[first_index-1]['audio_seconds']<=4
        and (rows[first_index-1]['readings'][name].get('state')=='locked' or
             rows[first_index-1]['readings'][name].get('current') in (0,total))
        and len({r['readings'][name]['current'] for r in numeric_clock})>=2
        and clocks and max(clocks)-min(clocks)<=1.25
        and rows[first_index-1]['audio_seconds']-1<=min(clocks)<=first_time
        and max(gaps,default=0)<=5.25
        and end_evidence=='two_idle_completed_samples')
    # A 4s clip can fit between two slow OCR calls. A single near-origin
    # sample is usable only with an observed stopped/locked predecessor,
    # literal completion, an independent same-attempt end frame and a
    # progressing successor clock. Two advancing samples can cover up to 5s.
    # Actual sound boundaries and full PCM lengths still gate all outputs.
    previous_row=rows[first_index-1] if first_index else {}
    previous_reading=previous_row.get('readings',{}).get(name,{})
    origin=(previous_reading.get('state') in ('idle','locked')
            and (previous_reading.get('state')=='locked' or previous_reading.get('current')==0
                 or previous_reading.get('current')==total and start_value==0)
            and 0<first_time-previous_row.get('audio_seconds',first_time)<=4)
    complete_frame=(end_confirmation or {}).get('readings',{}).get(name,{})
    literal_end=rows[end_index].get('readings',{}).get(name,{})
    short_progress=[r for r in own_active if r['readings'][name].get('current') is not None]
    short_clocks=[r['audio_seconds']-r['readings'][name]['current'] for r in short_progress]
    successor_progress=[r for r in rows[end_index:] if successor
        and 0<=r['audio_seconds']-rows[end_index]['audio_seconds']<=4
        and r.get('readings',{}).get(successor,{}).get('state')=='active'
        and r['readings'][successor].get('current') is not None]
    successor_clocks=[r['audio_seconds']-r['readings'][successor]['current'] for r in successor_progress]
    sustained_successor=(len(successor_clocks)>=2
        and len({r['readings'][successor]['current'] for r in successor_progress})>=2
        and successor_progress[-1]['readings'][successor]['current']>successor_progress[0]['readings'][successor]['current']
        and max(successor_clocks)-min(successor_clocks)<=1.25
        and successor_progress[0]['readings'][successor]['current'] in (0,1))
    sparse_short_transition=(total<=5 and 1<=len(own_active)<=2 and start_value in (0,1)
        and origin and complete_frame.get('state')=='idle'
        and first_time-start_value>=previous_row.get('audio_seconds',first_time)-.25
        and complete_frame.get('current')==complete_frame.get('total')==total
        and literal_end.get('state')=='idle' and literal_end.get('current')==literal_end.get('total')==total
        and total-start_value-1.25<=rows[end_index]['audio_seconds']-first_time<=total-start_value+1.75
        and max(gaps,default=0)<=4
        and (len(own_active)==1 and total<=4 and sustained_successor
             or len(own_active)==2 and len(short_clocks)==2
             and len({r['readings'][name]['current'] for r in short_progress})==2
             and short_progress[-1]['readings'][name]['current']>short_progress[0]['readings'][name]['current']
             and max(short_clocks)-min(short_clocks)<=1.25
             and end_evidence in ('idle_and_successor_active','two_idle_completed_samples')))
    sparse_delayed_origin=(delayed_origin_complete and len(own_active)>=2
        and max(gaps,default=0)<=5.25 and end_evidence=='two_idle_completed_samples')
    if len(own_active)<min(4,max(2,total)) and not (short_clock or sparse_short_clock or sparse_progress_clock or sparse_short_transition or sparse_delayed_origin):
        raise ValueError(f'{name}: 首轮播放状态观察不足。')
    idle_streak=0
    for row in samples:
        readings=row.get('readings',{})
        if sum(value.get('state')=='active' for value in readings.values())>1:
            raise ValueError('检测到多个播放器同时播放，不能确认单独音频。')
        reading=readings.get(name,{})
        idle_streak=idle_streak+1 if reading.get('state')=='idle' else 0
        if idle_streak>=2:raise ValueError(f'{name}: 首轮中途暂停，未确认连续播放。')
    numeric=[row for row in own_active if row['readings'][name].get('current') is not None]
    # On a 1-2s clip, the first literal reading can already be the duration.
    # Only discard an old end timer when a zero reset was actually observed.
    if start_value==total and zeros:
        numeric=[row for row in numeric if row['audio_seconds']>=zeros[0]['audio_seconds']]
    # Integer OCR is supporting evidence, not the playback clock. A single
    # misread digit or brief false zero cannot undo observed start/end states.
    # A sustained measured reset, however, proves this was not one full play.
    peak=0;peak_at=first_time;anomalies=[]
    for position,row in enumerate(numeric):
        current=row['readings'][name]['current']
        if current-peak>max(0,row['audio_seconds']-peak_at)+1.5:
            anomalies.append({'audio_seconds':row['audio_seconds'],'current':current})
            continue
        if current<peak-1:
            later=[value for value in numeric[position+1:] if
                   0<value['audio_seconds']-row['audio_seconds']<=2.5]
            completion=rows[end_index]['readings'][name].get('current')
            # A remote timer can be unreadable for longer than a fixed retry
            # window. Two later values back on the ORIGINAL timeline prove
            # that these low digits were OCR errors, rather than a restart.
            # A real restart stays on its shifted timeline and fails this
            # test; independent sound lengths and end states still must pass.
            recovered_values=[value for value in numeric[position+1:] if
                value['readings'][name]['current']>=peak and
                abs((value['readings'][name]['current']-peak)-
                    (value['audio_seconds']-peak_at))<=1.5]
            recovered=len(recovered_values)>=2
            recovered|=((completion==total or end_evidence in ('idle_reset_and_successor_active','saved_end_frame_and_successor_active','saved_end_frame_and_two_idle_samples','near_end_and_sustained_successor'))
                        and rows[end_index]['audio_seconds']-row['audio_seconds']<=2.5)
            low=[value for value in later if value['readings'][name]['current']<peak-1]
            if not recovered and len(low)>=2 and low[-1]['audio_seconds']-row['audio_seconds']>=.75:
                raise ValueError(f'{name}: 首轮中途重播或进度倒退。')
            anomalies.append({'audio_seconds':row['audio_seconds'],'current':current})
        if current>peak:peak=current;peak_at=row['audio_seconds']
    # No requirement for an active total/total frame, every integer to appear,
    # or every repaint to agree with one exact local clock offset.
    # Older journals were cleared immediately after clicking and can start
    # with an observed active zero. That is positive start evidence too;
    # requiring an earlier idle row regressed yesterday's valid recordings.
    start_interval=([prior[-1]['audio_seconds'],first_time] if prior else
                    [first_time-(start_value or 0)-1,first_time-(start_value or 0)])
    if recovered_start_interval is not None:start_interval=recovered_start_interval
    return {'name':name,'total':total,'start_interval':start_interval,
            'sampling_evidence':('locked_origin_clock_and_saved_completion' if sparse_delayed_origin
                else 'sparse_short_transition_and_saved_end' if sparse_short_transition
                else 'sparse_progress_clock' if sparse_progress_clock and len(own_active)<4 else 'standard'),
            'first_active':first_time,'end_observed':rows[end_index]['audio_seconds'],
            'end_evidence':end_evidence,'start_evidence':start_evidence,'active_samples':len(own_active),
            'numeric_samples':len(numeric),'timer_anomalies':anomalies}


def recorded_terminal_digit_evidence(rows,name,gaps,duration):
    """Recover a single compressed last digit only with full PCM tail evidence."""
    active=[(i,r) for i,r in enumerate(rows) if r.get('readings',{}).get(name,{}).get('state')=='active']
    if not active:return None
    first_index,first=active[0];last_index,last=active[-1]
    total=first['readings'][name].get('total')
    origin=first['readings'][name].get('current')
    if total is None or not 10<=total<60 or total%10!=9 or origin not in (0,1):return None
    wrong=total-9
    if last['readings'][name].get('current')!=wrong:return None
    near=[r for i,r in active if r['readings'][name].get('total')==total
          and r['readings'][name].get('current') in (total-2,total-1)]
    if len({r['readings'][name]['current'] for r in near})!=2:return None
    clocks=[r['audio_seconds']-r['readings'][name]['current'] for r in near]
    if max(clocks)-min(clocks)>1.25:return None
    if any(abs(c-(first['audio_seconds']-origin))>1.5 for c in clocks):return None
    if not 0<last['audio_seconds']-near[-1]['audio_seconds']<=1.5:return None
    # No sustained rewind, restart or intervening pause may be hidden here.
    late=[r for i,r in active if i>rows.index(near[-1])]
    if len(late)!=1:return None
    stopped=[(i,r) for i,r in enumerate(rows) if i>last_index]
    if len(stopped)<2:return None
    if not all(r.get('readings',{}).get(name,{}).get('state')=='idle'
        and r['readings'][name].get('total')==total
        and r['readings'][name].get('current')==wrong for _,r in stopped):return None
    a,b=stopped[:2]
    if not (0<a[1]['audio_seconds']-last['audio_seconds']<=2
            and 0<b[1]['audio_seconds']-a[1]['audio_seconds']<=2):return None
    nominal=(min(clocks)+max(clocks))/2+total
    tails=[g for g in gaps if g[1]>=duration-.02 and abs(g[0]-nominal)<=1.25
           and g[1]-g[0]>=.5 and duration>=nominal-.25]
    if len(tails)!=1:return None
    if abs(a[1]['audio_seconds']-nominal)>1.75:return None
    return {'end_index':a[0],'gap':tails[0],'nominal_end':nominal}


def segment_observed(folder,rows,order,rate,channels,samples,gaps,short_gaps,end_confirmation=None,*,trailing_successor=None):
    terminal=recorded_terminal_digit_evidence(rows,order[-1],gaps,len(samples)/rate)
    windows=[player_window(rows,name,order[index+1] if index+1<len(order) else trailing_successor,end_confirmation,
                         terminal if index==len(order)-1 else None)
             for index,name in enumerate(order)]
    if any(a['end_observed']>b['first_active']+1.75 for a,b in zip(windows,windows[1:])):
        raise ValueError('观察到的首轮播放器顺序不一致。')
    estimates={};positions=[];offset=0.0
    for index,window in enumerate(windows):
        name=window['name'];low,high=window['start_interval'];center=(low+high)/2
        if index==0:
            # Some clips legitimately begin with many seconds of silence.
            # A silence interval spanning the observed zero is start evidence;
            # do not move the cut to the first voiced word and lose silence.
            spanning=[gap for gap in gaps if gap[0]<=low and gap[1]>high+1.5 and gap[1]-gap[0]>=.3]
            leading=[gap for gap in gaps if gap[0]==0 and gap[1]>=.3 and abs(gap[1]-center)<=2]
            if spanning:
                gap=min(spanning,key=lambda value:value[1]-value[0])
                begin=max(0,center)
            elif len(leading)==1:gap=leading[0]
            else:
                # Startup may capture an old partial play before the verified
                # full round. Use its stopped interval near this observed
                # start, instead of demanding silence at sample zero.
                starts=[gap for gap in gaps if gap[1]-gap[0]>=.3
                        and low-1.5<=gap[1]<=high+1]
                if not starts:raise ValueError(f'{name}: 未确认录音开头的声音边界。')
                gap=min(starts,key=lambda value:abs(value[1]-center))
            # Estimate anew from this recording; never reuse yesterday's delay.
            if not spanning:
                if gap[1]<low-.5 or gap[1]>high+.5:offset=gap[1]-center
                begin=max(0,gap[1]-.05)
        else:
            low+=offset;high+=offset;center+=offset
            cut=lambda gap:min(max(center,gap[0]),gap[1]) if gap[1]-gap[0]>1.5 else sum(gap)/2
            candidates=[gap for gap in short_gaps if gap[1]>=low-.75 and gap[0]<=high+.75
                        and abs(cut(gap)-positions[-1]-windows[index-1]['total'])<=1.75]
            if not candidates:raise ValueError(f'{name}: 实际切换附近未确认声音边界。')
            gap=min(candidates,key=lambda value:abs(min(max(center,value[0]),value[1])-center))
            begin=cut(gap)
        positions.append(begin)
        estimates[name]={**window,'start':begin,'gap':gap,'visual_start_interval':[low,high],
                         'measured_audiovisual_offset_seconds':offset,
                         'boundary_evidence':window['end_evidence'],
                         'last_progress':window['total'],'excluded_stale_samples':[]}
    duration=len(samples)/rate
    try:from .segment_session import terminal_audio_end
    except ImportError:from segment_session import terminal_audio_end
    if trailing_successor:
        nominal=positions[-1]+windows[-1]['total']
        transition=windows[-1]['end_observed']+offset
        candidates=[g for g in short_gaps if abs(sum(g)/2-nominal)<=1.75
                    and abs(sum(g)/2-transition)<=1.75]
        if not candidates:raise ValueError('保留片段末尾未确认实际声音边界。')
        end=sum(min(candidates,key=lambda g:abs(sum(g)/2-nominal)))/2
    else:
        end=terminal_audio_end(gaps,duration,positions[-1],windows[-1]['total'],complete=True,
                               observed_end=windows[-1]['end_observed']+offset)
    bounds={name:[positions[index],positions[index+1] if index+1<len(order) else end]
            for index,name in enumerate(order)}
    for name,(begin,stop) in bounds.items():
        if not 0<=begin<stop<=duration or abs(stop-begin-estimates[name]['total'])>1.75:
            raise ValueError(f'{name}: 声音长度未通过完整首轮核对。')
    # All players must pass before any clips or accepted manifest are emitted.
    for name,(begin,stop) in bounds.items():
        with wave.open(str(Path(folder)/f'{name}.wav'),'wb') as output:
            output.setnchannels(channels);output.setsampwidth(2);output.setframerate(rate)
            output.writeframes(samples[round(begin*rate):round(stop*rate)].tobytes())
    manifest={'player_order':list(order),'task_type':'ab_only' if len(order)==2 else 'reference_ab',
              'bounds_seconds':bounds,'estimates':estimates,'complete_confirmed':False,
              'segmentation_version':VERSION,'boundary_method':'observed player start/end transitions + calibrated recorded sound',
              'target_text':None,'note':'自动候选切片；已核对实际播放切换与声音边界，未作人工回听确认。'}
    if end_confirmation:manifest['saved_end_frame_confirmation']=end_confirmation
    (Path(folder)/'clip_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    return manifest

