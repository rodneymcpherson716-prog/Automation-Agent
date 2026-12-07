"""Multiplayer HUD geometry and calibrated roster glyphs. No input APIs."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
os.environ.setdefault('OMP_THREAD_LIMIT', '1')
from pathlib import Path
import re
import threading
import cv2
import numpy as np

from config import get_player
from runtime_compat import TEAM_HUD_READER_ID

DYNAMIC_MULTIPLAYER_READER_ID = 'dynamic_multiplayer_live_hud'
_HUD_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix='mp_hud')

BASE=(1288,728)


def runs(values,gap=2):
    return np.split(values,np.flatnonzero(np.diff(values)>gap)+1) if len(values) else []


def roster_rows(frame):
    image=cv2.resize(frame,BASE,interpolation=cv2.INTER_AREA)
    # Crop top-right roster panel before HSV and float conversion (~20x lower memory/CPU).
    rx1,ry1,rx2,ry2=966,36,1256,170
    panel=image[ry1:ry2,rx1:rx2]
    hsv=cv2.cvtColor(panel,cv2.COLOR_BGR2HSV)
    b,g,r=(panel[:,:,i].astype(np.float32) for i in range(3))
    green=((hsv[:,:,0]>=40)&(hsv[:,:,0]<=90)&(hsv[:,:,1]>=80)&(g>85)&(g>r*1.3)&(g>b*1.1))
    gold=((hsv[:,:,0]>=12)&(hsv[:,:,0]<=38)&(hsv[:,:,1]>=100)&(r>110)&(g>60)&(r>g*1.15)&(g>b*1.4))
    x1,x2=1125-rx1,1228-rx1
    y1,y2=41-ry1,157-ry1
    counts=(green|gold)[y1:y2,x1:x2].sum(axis=1)
    groups=[row+41 for row in runs(np.flatnonzero(counts>=3)) if 4<=len(row)<=16]
    white=(hsv[:,:,1]<65)&(hsv[:,:,2]>190)
    white_counts=white.sum(axis=1)
    highlights=[]
    for group in runs(np.flatnonzero(white_counts>=100)):
        if not 18<=len(group)<=40:
            continue
        top,bottom=int(group[0])+ry1,int(group[-1])+ry1+1
        if white[top-ry1:bottom-ry1,1110-rx1:1233-rx1].mean()>=.55:
            highlights.append((top,bottom))
    if len(highlights)!=1:
        return image,[],dict(reason='highlighted player panel missing or ambiguous',highlights=highlights)
    top,bottom=highlights[0]
    rows=[]
    for group in groups:
        lo,hi=int(group[0])-1,int(group[-1])+2
        if top<=lo<bottom and lo>top+17:
            continue  # Tier/sponsor marks below the active player's name.
        plo,phi=max(0,lo-ry1),min(ry2-ry1,hi-ry1)
        totals=[int(mask[plo:phi,x1:x2].sum()) for mask in (green,gold)]
        color=int(np.argmax(totals))
        if max(totals)<20 or max(totals)/max(1,sum(totals))<.80:
            continue
        mask=(green,gold)[color][plo:phi,x1:x2]
        xs=np.flatnonzero(mask.any(axis=0))
        if not len(xs):
            continue
        left,right=1125+int(xs[0]),1125+int(xs[-1])+1
        glyph=(green,gold)[color][plo:phi,left-rx1:right-rx1].astype(np.uint8)*255
        rows.append(dict(team='GREEN' if color==0 else 'GOLD',rect=[left,lo,right-left,hi-lo],
                         glyph=glyph,active=top<=float(group.mean())<bottom))
    if (len(rows)!=4 or sum(row['active'] for row in rows)!=1
            or sorted(row['team'] for row in rows)!=['GOLD','GOLD','GREEN','GREEN']):
        return image,[],dict(reason='complete four-player green/gold roster unverified',
                              candidates=[dict(team=row['team'],rect=row['rect'],active=row['active']) for row in rows])
    return image,rows,dict(highlight=[top,bottom],reason=None)


def normalized_glyph(glyph):
    ys,xs=np.nonzero(glyph)
    if len(xs)<15:
        return None
    tight=glyph[ys.min():ys.max()+1,xs.min():xs.max()+1]
    return cv2.resize(tight,(192,32),interpolation=cv2.INTER_NEAREST)


class TeamHudReader:
    """Read a reviewed green/gold roster; AS is score, never a format cue."""
    def __init__(self,root,spec,reader,ready_reader):
        self.root=Path(root).resolve()
        self.reader=reader
        self.ready_reader=ready_reader
        self.spec=spec
        self.templates=[]
        self.cache=OrderedDict()
        if spec.get('format')!='ALTERNATE_SHOT' or spec.get('reader')!=TEAM_HUD_READER_ID:
            raise ValueError('Unknown multiplayer HUD calibration')
        for item in spec.get('roster_templates',[]):
            path=(self.root/item['file']).resolve()
            if not path.is_relative_to(self.root) or not path.is_file():
                raise ValueError('Roster calibration image missing')
            raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=item['sha256']:
                raise ValueError('Roster calibration image changed')
            glyph=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
            normalized=normalized_glyph(glyph) if glyph is not None else None
            if normalized is None:
                raise ValueError('Roster glyph calibration is blank')
            self.templates.append(dict(item,image=normalized,ratio=glyph.shape[1]/glyph.shape[0]))
        members={item['player']:item['team'] for item in self.templates}
        self.player = get_player()
        if (len(members)!=4 or sorted(members.values())!=['GOLD','GOLD','GREEN','GREEN']
                or self.player not in members):
            raise ValueError('Complete reviewed four-player roster required')
        self.members=members
        self.shot_templates=[]
        for item in spec.get('shot_templates',[]):
            path=(self.root/item['file']).resolve()
            raw=path.read_bytes() if path.is_file() else None
            if (not path.is_relative_to(self.root) or raw is None
                    or hashlib.sha256(raw).hexdigest()!=item['sha256']):
                raise ValueError('Shot-label calibration missing or changed')
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_GRAYSCALE)
            if (image is None or image.shape!=(25,30) or image.std()<8 or item['label'] not in
                    ('2ND SHOT','FOR BIRDIE','FOR PAR','FOR BOGEY')):
                raise ValueError('Unknown shot-label calibration')
            self.shot_templates.append((item['label'],image))

    def _ocr(self,image,psm):
        key=(image.shape,hashlib.sha256(image.tobytes()).digest(),psm)
        if key not in self.cache:
            result=self.reader(image,psm)
            if result.get('error'):
                return dict(text='', confidence=0.0, **result)
            self.cache[key]=result
        self.cache.move_to_end(key)
        while len(self.cache)>128:
            self.cache.popitem(last=False)
        return self.cache[key]

    def _identify(self,row):
        glyph=normalized_glyph(row['glyph'])
        if glyph is None:
            return None
        ratio=row['glyph'].shape[1]/row['glyph'].shape[0]
        scores={}
        for item in self.templates:
            if item['team']!=row['team'] or item['active']!=row['active']:
                continue
            if not .85<=ratio/item['ratio']<=1.15:
                continue
            score=float(cv2.matchTemplate(glyph,item['image'],cv2.TM_CCOEFF_NORMED)[0,0])
            scores[item['player']]=max(score,scores.get(item['player'],-1))
        ranked=sorted(scores.items(),key=lambda value:value[1],reverse=True)
        if not ranked or ranked[0][1]<.94 or len(ranked)>1 and ranked[0][1]-ranked[1][1]<.08:
            return None
        return dict(player=ranked[0][0],correlation=ranked[0][1])

    def _banner(self,image):
        patch=image[71:106,464:837]
        hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
        mask=cv2.inRange(hsv,(0,0,195),(179,55,255))
        variants=(patch,cv2.cvtColor(255-mask,cv2.COLOR_GRAY2BGR))
        results=[]
        raw=[]
        for candidate in variants:
            candidate=cv2.copyMakeBorder(candidate,5,5,5,5,cv2.BORDER_CONSTANT,value=(255,255,255))
            reading=self._ocr(candidate,7)
            text=' '.join(reading['text'].upper().split())
            raw.append(dict(text=text,confidence=reading['confidence']))
            results.append(text if reading['confidence']>=85 and text in ('WATCHING TEAMMATE','WATCHING OPPONENT') else None)
        return results[0].replace(' ','_') if results[0] is not None and results[0]==results[1] else None,raw

    @staticmethod
    def _dash(image):
        hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
        mask=cv2.inRange(hsv,(0,0,140),(179,70,255))
        ys,xs=np.nonzero(mask)
        if not len(xs) or len(xs)>20 or ys.max()-ys.min()>2:
            return False
        groups=runs(np.unique(xs),gap=1)
        return len(groups)==2 and all(1<=len(g)<=4 for g in groups)

    def _clock_and_label(self,image,rows,meta):
        top,bottom=meta['highlight']
        # Exclude the panel's left edge, colon and lower white border.
        clock=image[top+7:bottom-5,976:1013]
        hsv=cv2.cvtColor(clock,cv2.COLOR_BGR2HSV)
        white=((hsv[:,:,1]<65)&(hsv[:,:,2]>190)).mean()
        seconds=None
        raw=[]
        if white>=.6:
            for psm in (6,7):
                value=self._ocr(cv2.copyMakeBorder(clock,8,8,8,8,cv2.BORDER_CONSTANT,value=(255,255,255)),psm)
                text=value['text'].strip()
                match=re.fullmatch(r'[:;]?\s*(\d{1,2})',text)
                raw.append(dict(text=text,confidence=value['confidence']))
            values=[int(re.sub(r'[^0-9]','',value['text'])) if re.fullmatch(r'[:;]?\s*\d{1,2}',value['text'])
                    and value['confidence']>=85 else None for value in raw]
            if len(values)==2 and values[0] is not None and values[0]==values[1] and 0<=values[0]<=90:
                seconds=values[0]
        label=image[top+3:bottom-3,1024:1058]
        text_label=None
        label_raw=[]
        if self._dash(image[top+3:bottom-6,1028:1053]):
            inactive=[row for row in rows if not row['active']]
            if all(self._dash(image[max(0,row['rect'][1]-2):row['rect'][1]+12,1095:1107]) for row in inactive):
                text_label='NOT_STARTED'
        else:
            hsv=cv2.cvtColor(label,cv2.COLOR_BGR2HSV)
            label=cv2.cvtColor(255-cv2.inRange(hsv,(0,0,170),(179,70,255)),cv2.COLOR_GRAY2BGR)
            label=cv2.copyMakeBorder(label,4,4,4,4,cv2.BORDER_CONSTANT,value=(255,255,255))
            values=[]
            for psm in (6,11):
                value=self._ocr(label,psm)
                text=' '.join(value['text'].upper().split())
                label_raw.append(dict(text=text,confidence=value['confidence']))
                values.append(text if value['confidence']>=85 and re.fullmatch(r'(?:\d{1,2}(?:ST|ND|RD|TH) SHOT|FOR (?:EAGLE|BIRDIE|PAR|BOGEY|DOUBLE BOGEY|TRIPLE BOGEY))',text) else None)
            if values[0] is not None and values[0]==values[1]:
                text_label=values[0]
            if text_label is None:
                # Full reviewed label, including its ordinal suffix and SHOT.
                patch=image[top+3:top+28,1026:1056]
                mask=cv2.inRange(cv2.cvtColor(patch,cv2.COLOR_BGR2HSV),(0,0,170),(179,70,255))
                for name,template in self.shot_templates:
                    score=float(cv2.matchTemplate(mask,template,cv2.TM_CCOEFF_NORMED)[0,0])
                    if score>=.98 and cv2.absdiff(mask,template).mean()<=3:
                        text_label=name
                        label_raw.append(dict(template=name,correlation=score))
        return seconds,text_label,dict(clock=raw,label=label_raw)

    def read(self,frame):
        image,rows,meta=roster_rows(frame)
        if not rows:
            return dict(valid=False,reason=meta['reason'],geometry=meta)
        recognized=[]
        for row in rows:
            who=self._identify(row)
            if who is None:
                return dict(valid=False,reason='unrecognized roster glyph',geometry=meta)
            recognized.append(dict(who,team=row['team'],active=row['active'],rect=row['rect']))
        if len({row['player'] for row in recognized})!=4 or {row['player']:row['team'] for row in recognized}!=self.members:
            return dict(valid=False,reason='roster membership changed or ambiguous')
        active=next(row for row in recognized if row['active'])
        own_team=self.members[self.player]
        watching,banner_raw=self._banner(image)
        if (watching=='WATCHING_TEAMMATE' and (active['team']!=own_team or active['player']==self.player)
                or watching=='WATCHING_OPPONENT' and active['team']==own_team):
            return dict(valid=False,reason='watching banner conflicts with highlighted player/team')
        ready=bool(self.ready_reader(frame)) if self.ready_reader is not None else False
        phase=watching or ('OWN_READY' if active['player']==self.player and ready else
                           'OWN_SHOT_IN_PROGRESS' if active['player']==self.player else 'OTHER_PLAYER_ACTIVE')
        seconds,label,readings=self._clock_and_label(image,rows,meta)
        score=min(row['correlation'] for row in recognized)
        return dict(valid=True,format='ALTERNATE_SHOT',players=sorted(self.members),teams=self.members,
                    active_player=active['player'],ball_owner=active['player'],ball_team=active['team'],
                    turn_state=phase,seconds_left=seconds,shot_label=label,roster=recognized,
                    ready_controls=ready,confidence=score,
                    raw=dict(banner=banner_raw,active_fields=readings,geometry=meta),
                    source=TEAM_HUD_READER_ID)


class DynamicMultiplayerHudReader:
    """Dynamic OCR reader for 2-to-4 player live multiplayer HUDs without hardcoded opponent templates.

    Detects the single bright white active-player row across slots 1..4, verifies
    whether the configured local player owns the highlighted row, checks the top-center
    watching banner, reads the live `:SS` shot clock and shot label directly off the
    active row, and verifies at least one inactive opponent row in the top-right roster.
    """

    def __init__(self, reader, ready_reader, *, expected_players=4, game_format='STROKE_PLAY', digit_ocr=None):
        if not 2 <= int(expected_players) <= 4:
            raise ValueError('expected_players must be between 2 and 4')
        self.reader = reader
        self.ready_reader = ready_reader
        self.expected_players = int(expected_players)
        self.game_format = game_format
        self.player = get_player()
        self.digit_ocr = digit_ocr
        self.cache = OrderedDict()
        self._cache_lock = threading.Lock()
        self._last_frame_result = None

    def _ocr(self, image, psm):
        key = (image.shape, hashlib.sha256(image.tobytes()).digest(), psm)
        with self._cache_lock:
            cached = self.cache.get(key)
            if cached is not None:
                self.cache.move_to_end(key)
                return cached
        result = self.reader(image, psm)
        if result.get('error'):
            return dict(text='', confidence=0.0, **result)
        with self._cache_lock:
            self.cache[key] = result
            self.cache.move_to_end(key)
            while len(self.cache) > 128:
                self.cache.popitem(last=False)
        return result

    def _digit_string(self, gray_patch, psm):
        if self.digit_ocr is not None:
            return self.digit_ocr(gray_patch, psm)
        import pytesseract
        return pytesseract.image_to_string(
            gray_patch,
            config=f'--psm {psm} -c tessedit_char_whitelist=0123456789',
        ).strip()

    @staticmethod
    def _normalize_id(text):
        return re.sub(r'[^a-z0-9]', '', str(text or '').lower())

    @staticmethod
    def _find_active_band(image):
        rx1, ry1, rx2, ry2 = 940, 36, 1256, 205
        panel = image[ry1:ry2, rx1:rx2]
        hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
        white = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 185)
        name_white = white[:, 1105 - rx1:1233 - rx1].mean(axis=1) >= 0.45
        highlights = []
        for group in runs(np.flatnonzero(name_white)):
            if not 20 <= len(group) <= 42:
                continue
            top, bottom = int(group[0]) + ry1, int(group[-1]) + ry1 + 1
            if (white[top - ry1:bottom - ry1, 1105 - rx1:1233 - rx1].mean() >= 0.55
                    and white[top - ry1:bottom - ry1, 950 - rx1:1018 - rx1].mean() >= 0.30):
                highlights.append((top, bottom))
        return highlights

    @staticmethod
    def _count_inactive_rows(image, top, bottom):
        """Count dark compact opponent/player rows stacked above/below the white active bar."""
        rx1, ry1, rx2, ry2 = 1085, 38, 1232, 205
        panel = image[ry1:ry2, rx1:rx2]
        hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
        # Compact inactive rows have a dark navy-slate bar (B >= R) with white player text.
        dark_slate = (hsv[:, :, 2] < 175) & (hsv[:, :, 1] < 200) & (panel[:, :, 0] >= panel[:, :, 2])
        white_text = (hsv[:, :, 1] < 75) & (hsv[:, :, 2] > 175)
        inactive_bands = []
        row_mask = dark_slate.mean(axis=1) >= 0.45
        for group in runs(np.flatnonzero(row_mask), gap=1):
            lo, hi = int(group[0]) + ry1, int(group[-1]) + ry1 + 1
            # Exclude rows overlapping the bright white active bar.
            if not (hi <= top + 2 or lo >= bottom - 2):
                continue
            height = hi - lo
            if height < 14:
                continue
            # Multiple stacked dark rows can merge into one contiguous vertical run (~27px each).
            slots = max(1, min(3, round(height / 27.0)))
            slot_h = height / slots
            for idx in range(slots):
                slo = int(round(lo + idx * slot_h))
                shi = int(round(lo + (idx + 1) * slot_h))
                if shi - slo < 12:
                    continue
                if white_text[slo - ry1:shi - ry1, :].mean() >= 0.015:
                    inactive_bands.append((slo, shi))
        # Keep only compact player rows tightly stacked near the active bar (<= 10px gap).
        above = sorted([b for b in inactive_bands if b[1] <= top + 2], key=lambda b: b[1], reverse=True)
        below = sorted([b for b in inactive_bands if b[0] >= bottom - 2], key=lambda b: b[0])
        kept = []
        cursor_top = top
        for b in above:
            if cursor_top - b[1] <= 12:
                kept.append(b)
                cursor_top = b[0]
            else:
                break
        cursor_bot = bottom
        for b in below:
            if b[0] - cursor_bot <= 12:
                kept.append(b)
                cursor_bot = b[1]
            else:
                break
        return sorted(kept, key=lambda b: b[0])

    def _banner(self, image):
        patch = image[54:108, 440:860]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0, 0, 195), (179, 55, 255))
        variants = (patch, cv2.cvtColor(255 - mask, cv2.COLOR_GRAY2BGR))
        results = []
        raw = []
        for candidate in variants:
            candidate = cv2.copyMakeBorder(candidate, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            reading = self._ocr(candidate, 7)
            text = ' '.join(reading['text'].upper().split())
            raw.append(dict(text=text, confidence=reading['confidence']))
            results.append(text if reading['confidence'] >= 85 and text in ('WATCHING TEAMMATE', 'WATCHING OPPONENT') else None)
        return results[0].replace(' ', '_') if results[0] is not None and results[0] == results[1] else None, raw

    def _read_clock_and_label(self, image, top, bottom):
        ck_patch = image[top + 3:bottom - 2, 948:1016]
        ck_gray = cv2.cvtColor(ck_patch, cv2.COLOR_BGR2GRAY)
        dark = (ck_gray < 140).astype(np.uint8) * 255
        _, _, stats, _ = cv2.connectedComponentsWithStats(dark)
        digits = sorted([s for s in stats[1:] if s[3] >= 10 and s[4] >= 15 and s[0] > 0], key=lambda s: s[0])
        seconds = None
        clock_raw = []
        clock_right = 1012
        if digits:
            digits = digits[:2]
            x1 = min(int(s[0]) for s in digits)
            y1 = min(int(s[1]) for s in digits)
            x2 = max(int(s[0] + s[2]) for s in digits)
            y2 = max(int(s[1] + s[3]) for s in digits)
            clock_right = 948 + x2
            ck_big = cv2.copyMakeBorder(
                cv2.resize(ck_gray[y1:y2, x1:x2], None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC),
                12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255,
            )
            votes = []
            for psm in (6, 7):
                txt = self._digit_string(ck_big, psm)
                clock_raw.append(dict(psm=psm, text=txt))
                if re.fullmatch(r'\d{1,2}', txt) and 0 <= int(txt) <= 90:
                    votes.append(int(txt))
                else:
                    votes.append(None)
            if len(votes) == 2 and votes[0] is not None and votes[0] == votes[1]:
                seconds = votes[0]
        # Locate dark blue/slate score badge on the right of the shot label (x=1025..1085).
        bar_gray = cv2.cvtColor(image[top + 4:bottom - 4, 1020:1085], cv2.COLOR_BGR2GRAY)
        dark_cols = np.flatnonzero((bar_gray < 130).mean(axis=0) >= 0.65)
        score_left = 1020 + int(dark_cols[0]) if len(dark_cols) else 1044
        label_left = max(994, min(clock_right + 3, score_left - 18))
        label_raw = []
        text_label = None
        if score_left - label_left >= 12:
            lb_patch = image[top + 2:bottom - 2, label_left:score_left - 1]
            lb_gray = cv2.cvtColor(lb_patch, cv2.COLOR_BGR2GRAY)
            # Check for explicit shot text (2ND SHOT, FOR BIRDIE, etc.) vs pre-shot dash/trophy.
            lb_big = cv2.copyMakeBorder(
                cv2.resize(lb_gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC),
                10, 10, 10, 10, cv2.BORDER_CONSTANT, value=255,
            )
            lb_bgr = cv2.cvtColor(lb_big, cv2.COLOR_GRAY2BGR)
            for psm in (6, 11):
                val = self._ocr(lb_bgr, psm)
                txt = ' '.join(val['text'].upper().split())
                label_raw.append(dict(psm=psm, text=txt, confidence=val['confidence']))
                txt = re.sub(r'\bIST\s+SHOT\b', '1ST SHOT', txt)
                txt = re.sub(r'\bOND\s+SHOT\b', '2ND SHOT', txt)
                if re.search(r'(?:\d{1,2}(?:ST|ND|RD|TH)\s+SHOT|FOR\s+(?:EAGLE|BIRDIE|PAR|BOGEY|DOUBLE\s+BOGEY|TRIPLE\s+BOGEY))', txt):
                    m = re.search(r'(\d{1,2}(?:ST|ND|RD|TH)\s+SHOT|FOR\s+(?:EAGLE|BIRDIE|PAR|BOGEY|DOUBLE\s+BOGEY|TRIPLE\s+BOGEY))', txt)
                    if m:
                        text_label = m.group(1)
                        break
            if text_label is None and int((lb_gray < 160).sum()) < 130:
                # Opening tee shot displays only a tiny '-' dash (and optional trophy icon).
                text_label = '1ST SHOT'
        return seconds, text_label, dict(clock=clock_raw, label=label_raw)

    def _read_active_name(self, image, top, orig_frame=None):
        # Skip the colorful country flag (1100..1128, strictly right of the score box)
        # and OCR the dark username on white.
        fpatch = image[top + 2:top + 17, 1100:1128]
        fhsv = cv2.cvtColor(fpatch, cv2.COLOR_BGR2HSV)
        fcols = np.flatnonzero((fhsv[:, :, 1] >= 100).sum(axis=0) >= 2)
        if len(fcols):
            nstart = 1100 + int(fcols[-1]) + 2
        else:
            nstart = 1106
        if orig_frame is not None and orig_frame.shape[1] > BASE[0]:
            oh, ow = orig_frame.shape[:2]
            sy, sx = oh / BASE[1], ow / BASE[0]
            nm_crop = orig_frame[round((top + 1) * sy):round((top + 19) * sy),
                                 round((nstart + 1) * sx):round(1214 * sx)]
            scale = max(2, round(3 / sx))
        else:
            nm_crop = image[top + 1:top + 19, nstart:1226]
            scale = 3
        nm_big = cv2.copyMakeBorder(
            cv2.resize(nm_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
            10, 10, 10, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255),
        )
        reading = self._ocr(nm_big, 7)
        cleaned = self._normalize_id(reading.get('text', ''))
        conf = float(reading.get('confidence', 0.0))
        word_confs = [
            float(w.get('confidence', 0.0))
            for w in reading.get('words', ())
            if self.player in self._normalize_id(w.get('text', ''))
        ]
        if word_confs:
            conf = max(conf, max(word_confs))
        # Team matches print usernames in green/gold on white, which looks faded in
        # standard BGR2GRAY; taking the min RGB channel makes green/gold/black all crisp black.
        if not (self.player in cleaned and conf >= 75.0) and nm_crop.size:
            min_ch = nm_crop.min(axis=2)
            min_big = cv2.copyMakeBorder(
                cv2.resize(min_ch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
                12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255,
            )
            min_reading = self._ocr(cv2.cvtColor(min_big, cv2.COLOR_GRAY2BGR), 7)
            min_cleaned = self._normalize_id(min_reading.get('text', ''))
            min_conf = float(min_reading.get('confidence', 0.0))
            min_word_confs = [
                float(w.get('confidence', 0.0))
                for w in min_reading.get('words', ())
                if self.player in self._normalize_id(w.get('text', ''))
            ]
            if min_word_confs:
                min_conf = max(min_conf, max(min_word_confs))
            if (self.player in min_cleaned and min_conf > conf) or (not cleaned and min_cleaned):
                cleaned, conf, reading = min_cleaned, min_conf, min_reading
        return cleaned, conf, reading

    def read(self, frame):
        frame_key = (frame.shape, hashlib.sha256(frame.tobytes()).digest())
        with self._cache_lock:
            if self._last_frame_result is not None and self._last_frame_result[0] == frame_key:
                return dict(self._last_frame_result[1])
        image = cv2.resize(frame, BASE, interpolation=cv2.INTER_AREA)
        highlights = self._find_active_band(image)
        if len(highlights) != 1:
            res = dict(valid=False, reason='highlighted player panel missing or ambiguous', highlights=highlights)
            with self._cache_lock:
                self._last_frame_result = (frame_key, res)
            return dict(res)
        top, bottom = highlights[0]
        inactive_bands = self._count_inactive_rows(image, top, bottom)
        total_rows = 1 + len(inactive_bands)
        if not 2 <= total_rows <= 4:
            res = dict(
                valid=False,
                reason=f'multiplayer roster rows unverified (detected {total_rows})',
                highlight=[top, bottom],
                inactive_bands=inactive_bands,
            )
            with self._cache_lock:
                self._last_frame_result = (frame_key, res)
            return dict(res)
        f_name = _HUD_POOL.submit(self._read_active_name, image, top, frame)
        f_banner = _HUD_POOL.submit(self._banner, image)
        f_clock = _HUD_POOL.submit(self._read_clock_and_label, image, top, bottom)
        ready = bool(self.ready_reader(frame)) if self.ready_reader is not None else False
        active_name, name_conf, name_raw = f_name.result()
        watching, banner_raw = f_banner.result()
        seconds, label, active_fields = f_clock.result()
        is_our_row = bool(active_name and (self.player in active_name or active_name == self.player))
        active_player = self.player if is_our_row else (active_name or 'opponent_1')
        if watching in ('WATCHING_OPPONENT', 'WATCHING_TEAMMATE') and is_our_row:
            res = dict(valid=False, reason='watching banner conflicts with highlighted local player')
            with self._cache_lock:
                self._last_frame_result = (frame_key, res)
            return dict(res)
        if watching is not None:
            phase = watching
        elif is_our_row and ready:
            phase = 'OWN_READY'
        elif is_our_row:
            phase = 'OWN_SHOT_IN_PROGRESS'
        else:
            phase = 'OTHER_PLAYER_ACTIVE'
        # Build a deterministic unique roster list matching the observed row count (2..4).
        opponents = []
        if not is_our_row and active_player != self.player:
            opponents.append(active_player)
        idx = 1
        while 1 + len(opponents) < total_rows:
            cand = f'opponent_{idx}'
            idx += 1
            if cand != self.player and cand not in opponents:
                opponents.append(cand)
        players = sorted([self.player] + opponents)
        conf = max(0.86, min(0.99, name_conf / 100.0)) if (is_our_row and name_conf >= 75) else (
            0.90 if not is_our_row else name_conf / 100.0
        )
        res = dict(
            valid=True,
            format=self.game_format,
            players=players,
            teams={},
            active_player=active_player,
            ball_owner=active_player,
            ball_team=None,
            turn_state=phase,
            seconds_left=seconds,
            shot_label=label,
            ready_controls=ready,
            confidence=conf,
            multiplayer_rows=total_rows,
            raw=dict(
                banner=banner_raw,
                active_name=name_raw,
                active_fields=active_fields,
                highlight=[top, bottom],
                inactive_bands=inactive_bands,
            ),
            source=DYNAMIC_MULTIPLAYER_READER_ID,
        )
        with self._cache_lock:
            self._last_frame_result = (frame_key, res)
        return dict(res)
