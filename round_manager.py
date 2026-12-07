"""Verified scorecard and nine-hole sequencing. Native input stays in V48."""
import re
import time
import cv2

from agent.round_recovery import observation_windows
from exceptions.cleanup import preserve_failure


class ContinueNotReady(RuntimeError):
    """The Continue click was withheld before any button input."""


def scorecard(frame,ocr):
    h,w=frame.shape[:2]
    white=cv2.inRange(frame,(210,210,210),(255,255,255))
    contours,_=cv2.findContours(white,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours,key=cv2.contourArea,reverse=True):
        x,y,cw,ch=cv2.boundingRect(contour)
        if not (.35*w<cw<.65*w and .30*h<ch<.60*h and .18*w<x<.40*w and .20*h<y<.44*h):
            continue
        top=max(0,y-round(.055*h))
        header=' '.join(ocr(frame[top:y,x:x+cw],modes=(6,7),scale=3))
        if not all(re.search(r'\b'+word+r'\b',header) for word in ('SCORECARD','STATS','METER')):
            continue
        body=' '.join(ocr(frame[y:y+round(.55*ch),x:x+cw],modes=(6,),scale=3))
        if not all(re.search(r'\b'+word+r'\b',body) for word in ('PUTTS','PAR')):
            continue
        # A Continue control must actually be visible inside the result modal.
        area=frame[y+round(.70*ch):y+ch,x+round(.60*cw):x+cw]
        hsv=cv2.cvtColor(area,cv2.COLOR_BGR2HSV)
        gray=cv2.inRange(hsv,(0,0,60),(179,65,185))
        buttons,_=cv2.findContours(gray,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for button in buttons:
            bx,by,bw,bh=cv2.boundingRect(button)
            if not (2<bw/max(bh,1)<5 and bw>.10*cw and bh>.025*ch):
                continue
            # Rounded button edges can OCR as arrows/letters. Read the text
            # interior while keeping the full verified rectangle for input.
            patch=area[by+round(.12*bh):by+bh-round(.12*bh),
                       bx+round(.10*bw):bx+bw-round(.10*bw)]
            words=[re.sub('[^A-Z]','',s.upper()) for s in ocr(patch,modes=(6,7),scale=4)]
            if len(words)<2 or any(s!='CONTINUE' for s in words):
                continue
            return dict(kind='completed_scorecard',rect=[x,top,cw,y+ch-top],
                        button=[x+round(.60*cw)+bx,y+round(.70*ch)+by,bw,bh],
                        header=header,body=body)
    return None


def _read_intro_hole_number(banner, ocr):
    """Read WGT's wide squat white-on-blue intro numeral with vertical aspect normalization."""
    h, w = banner.shape[:2]
    # The hole number sits right after 'HOLE ' (roughly 10% to 30% of banner width).
    num_crop = banner[:, round(.10 * w):round(.30 * w)]
    mask = cv2.inRange(num_crop, (215, 215, 215), (255, 255, 255))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    glyphs = [s for s in stats[1:] if s[0] > 0 and s[3] >= max(4, round(.25 * h)) and s[4] >= 10]
    if not glyphs:
        return None
    gx1 = min(int(s[0]) for s in glyphs)
    gy1 = min(int(s[1]) for s in glyphs)
    gx2 = max(int(s[0] + s[2]) for s in glyphs)
    gy2 = max(int(s[1] + s[3]) for s in glyphs)
    sub = 255 - mask[gy1:gy2, gx1:gx2]
    # WGT's intro numerals are ~1:1 square; stretching vertically 2x restores normal digit proportions.
    norm = cv2.resize(sub, None, fx=3, fy=6, interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(norm, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)
    padded_bgr = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
    votes = []
    for label in ocr(padded_bgr, modes=(8, 13), scale=1):
        clean = re.sub(r'[^0-9]', '', label)
        if re.fullmatch(r'\d{1,2}', clean) and 1 <= int(clean) <= 18:
            votes.append(int(clean))
    if len(votes) >= 2 and len(set(votes)) == 1:
        return votes[0]
    return None


def hole_intro(frame, ocr, expected):
    """Identify the course-info panel for the exact next hole (or any hole when expected is None)."""
    height, width = frame.shape[:2]
    white = cv2.inRange(frame, (235,)*3, (255,)*3)
    contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (.40*width < w < .55*width and .43*height < h < .60*height
                and .23*width < x < .35*width and .20*height < y < .32*height):
            continue
        banner = frame[y+round(.235*h):y+round(.30*h), x+round(.027*w):x+round(.44*w)]
        labels = ocr(banner, modes=(7,), scale=4)
        # The compact PAR 5 glyph can OCR as PARS. The adjacent HANDICAP
        # label still verifies the banner layout and the hole number is exact.
        par_tail = r'PAR(?:\s*[3-6]\b|S\s+HANDICAP\b)'
        detected_hole = None
        if expected is not None:
            pattern = rf'\bHOLE\s+{expected}\s+{par_tail}'
            if any(re.search(pattern, label.upper()) for label in labels):
                detected_hole = expected
        else:
            for label in labels:
                match = re.search(rf'\bHOLE\s+(\d{{1,2}})\s+{par_tail}', label.upper())
                if match and 1 <= int(match.group(1)) <= 18:
                    detected_hole = int(match.group(1))
                    break
        if detected_hole is None and any(re.search(rf'\bHOLE\s+\S+\s+{par_tail}', label.upper()) for label in labels):
            # Stylized wide white-on-blue numerals (e.g. Hole 6 / 8 -> '&') can fail
            # raw banner OCR; confirm the hole digit on the aspect-normalized white glyph.
            digit = _read_intro_hole_number(banner, ocr)
            if digit is not None and (expected is None or digit == expected):
                detected_hole = digit
        if detected_hole is None:
            continue
        bx, by = x+round(.79*w), y+round(.882*h)
        bw, bh = round(.17*w), round(.10*h)
        interior = frame[by+round(.28*bh):by+round(.78*bh), bx+round(.13*bw):bx+round(.87*bw)]
        words = [re.sub('[^A-Z]', '', label.upper()) for label in ocr(interior, modes=(6,7), scale=4)]
        if len(words) >= 2 and all(word == 'CONTINUE' for word in words):
            return {'kind': 'hole_intro', 'hole': detected_hole, 'button': [bx, by, bw, bh]}
    return None


def next_hole(hole):
    if type(hole) is not int or not 1<=hole<=18:
        raise RuntimeError('Current hole number is unverified')
    return hole%18+1


def continue_to_tee(live,safety,sct,rect,previous,timeout=90):
    """One guarded Continue click; never repeat it after an ambiguous outcome."""
    expected=next_hole(previous)
    completing_round = getattr(safety, 'complete_round', False) is True
    first=None
    generation = getattr(safety, 'focus_generation', None)
    interval = timeout if completing_round else min(timeout,20)
    for reopened in observation_windows(safety, interval, 'Waiting for the scorecard Continue button'):
        safety.check()
        frame=live.capture(sct,rect)
        current_generation = getattr(safety, 'focus_generation', None)
        if reopened or generation != current_generation:
            first = None
        generation = current_generation
        found=scorecard(frame,live.ocr_variants)
        if found is not None and first is not None and found['button']==first['button']:
            try:
                _click_continue(live,safety,sct,rect,frame,found,'round_continue_verified',previous)
            except ContinueNotReady:
                if not completing_round:
                    raise
                found = None
            else:
                return await_tee(live,safety,sct,rect,expected,timeout)
        first=found
        safety.wait(.25)
    raise RuntimeError('Completed scorecard/Continue control could not be verified twice')


def _click_continue(live,safety,sct,rect,frame,first,detection,hole):
    # Fresh pixel proof after OCR, before sending any input.
    focus_generation = getattr(safety, 'focus_generation', None)
    safety.check()
    if getattr(safety, 'focus_generation', None) != focus_generation:
        raise ContinueNotReady('Focus recovered before Continue; refresh the controls')
    fresh=live.capture(sct,rect)
    x,y,w,h=first['button']
    if not (fresh[y:y+h,x:x+w]==frame[y:y+h,x:x+w]).all():
        raise ContinueNotReady('Continue button changed before input; no click')
    pad = rect.get('chrome_pad') or (0, 0, 0, 0)
    sx,sy=rect['left']+x+w//2-pad[0],rect['top']+y+h//2-pad[1]
    if not live.point_in_target_window(safety.hwnd,sx,sy):
        raise ContinueNotReady('Continue control is occluded')
    live.diagnostic_state(detection,dict(hole=hole,panel=first),fresh)
    live.move_to(sx,sy)
    safety.check()
    if getattr(safety, 'focus_generation', None) != focus_generation:
        raise ContinueNotReady('Focus recovered before Continue; refresh the controls')
    safety.press()
    with preserve_failure('Release Continue click', safety.release):
        safety.wait(.035)


def await_tee(live,safety,sct,rect,expected,timeout=90,require_intro=False):
    intro_clicked=False
    for _ in observation_windows(safety, timeout, f'Waiting for the tee at hole {expected}'):
        safety.wait(.5)
        frame=live.capture(sct,rect)
        # Cheap gate: avoid full OCR during the loading/scorecard animation.
        if live.swing_button(frame,rect) is None or live.ready_meter(frame,rect) is None:
            if intro_clicked:
                continue
            panel=hole_intro(frame,live.ocr_variants,expected)
            if panel is not None:
                safety.check()
                confirm=live.capture(sct,rect)
                if hole_intro(confirm,live.ocr_variants,expected)!=panel:
                    continue  # A loading panel can settle without having received a click.
                try:
                    _click_continue(live,safety,sct,rect,confirm,panel,'hole_intro_continue_verified',expected)
                except ContinueNotReady:
                    if getattr(safety, 'complete_round', False) is not True:
                        raise
                    continue
                intro_clicked=True
                print(f'Continue clicked for hole {expected}.',flush=True)
            continue
        if require_intro and not intro_clicked:
            raise RuntimeError('Expected a verified hole introduction before starting play')
        observed=live.stable_state(safety,sct,rect,timeout=30,expected={'hole':expected,'shot':1})
        if observed is None:
            continue
        state,_=observed
        if state.get('hole')!=expected or state.get('shot')!=1:
            raise RuntimeError('Next tee identity disagrees; no swing')
        return state
    raise RuntimeError('Next tee not verified after Continue; no automatic retry')


def run_round(live,safety,sct,rect,reference,holes,max_shots,*,expected_start=None):
    completed=[]
    for index in range(1,holes+1):
        live.DIAGNOSTICS.scope=f'hole_{index:02d}_'
        live.GAME.completed=False
        live.GAME.completed_hole=None
        live.DIAGNOSTICS.event('round_hole_started',round_hole=index,requested_holes=holes)
        if (index==1 and expected_start is None and sct is not None
                and getattr(safety,'complete_round',False) is True):
            safety.check()
            startup_frame=live.capture(sct,rect)
            if live.swing_button(startup_frame,rect) is None or live.ready_meter(startup_frame,rect) is None:
                intro=hole_intro(startup_frame,live.ocr_variants,None)
                if intro is not None:
                    tee=await_tee(live,safety,sct,rect,intro['hole'],require_intro=True)
                    expected_start=dict(hole=tee['hole'],shot=tee['shot'])
        result=live.run_hole(safety,sct,rect,reference,max_shots,expected_start=expected_start)
        if result!='complete':
            raise RuntimeError('Hole completion is unverified; round cannot advance')
        current=getattr(live.GAME,'completed_hole',None)
        if type(current) is not int or not 1<=current<=18:
            raise RuntimeError('Completed hole number is unverified')
        if expected_start is not None and current!=expected_start['hole']:
            raise RuntimeError('Completed hole does not match the verified tee; round cannot advance')
        if current in completed:
            raise RuntimeError('Duplicate completed hole; round cannot advance')
        completed.append(current)
        live.DIAGNOSTICS.state('round_progress',dict(requested=holes,completed_holes=completed))
        live.DIAGNOSTICS.event('round_hole_verified',round_hole=index,hole=current,completed_holes=completed)
        if index<holes:
            tee=continue_to_tee(live,safety,sct,rect,current)
            expected_start=dict(hole=tee['hole'],shot=tee['shot'])
    return dict(outcome='round_complete',requested_holes=holes,completed_holes=completed)
