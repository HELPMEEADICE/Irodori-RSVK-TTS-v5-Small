use anyhow::{Context, Result};
use serde_json::Value;
pub fn apply(body: &mut Value) -> Result<()> {
    let mut first = None;
    for key in [
        "emotion_text",
        "emotion",
        "emo_text",
        "instructions",
        "instruct",
    ] {
        let Some(raw) = body
            .as_object_mut()
            .context("Expected JSON object")?
            .remove(key)
        else {
            continue;
        };
        if !raw.is_null() {
            let text = raw.as_str().context("Expected string emotion")?.trim();
            if first.is_none() && !text.is_empty() {
                first = Some(text.to_owned());
            }
        }
    }
    if let Some(text) = first {
        if body["style_caption"].is_null()
            || body["style_caption"]
                .as_str()
                .is_some_and(|s| s.trim().is_empty())
        {
            body["style_caption"] = Value::String(caption(&text).unwrap_or(text));
        }
    }
    Ok(())
}
fn strip<'a>(s: &'a str, choices: &[&str], prefix: bool) -> &'a str {
    choices
        .iter()
        .find_map(|x| {
            if prefix {
                s.strip_prefix(x)
            } else {
                s.strip_suffix(x)
            }
        })
        .unwrap_or(s)
}
fn caption(text: &str) -> Option<String> {
    let s = text
        .replace("柔和", "柔~")
        .replace("并且", ",")
        .replace("而且", ",")
        .replace("但是", ",");
    let mut phrases = vec![];
    for part in s
        .split(|c: char| c.is_whitespace() || "，、,。！？!；;又但且和".contains(c))
        .filter(|p| !p.is_empty())
    {
        let part = part.replace("柔~", "柔和");
        let word = strip(&part, &["用", "以"], true);
        let strong = strip(word, &["非常", "很", "特别", "十分"], true);
        let mild = strip(
            strong,
            &[
                "有点",
                "有些",
                "稍微",
                "略微",
                "一点",
                "带点",
                "带着一点点",
                "带着一点",
            ],
            true,
        );
        let degree = if strong != word {
            "とても"
        } else if mild != strong {
            "少し"
        } else {
            ""
        };
        let word = strip(
            strip(mild, &["说话", "说", "朗读"], false),
            &["的语气", "的口吻", "地", "的"],
            false,
        );
        let style = match word {
            "开心" | "快乐" | "高兴" | "愉快" | "喜悦" => "明るく嬉しそうに",
            "兴奋" | "激动" | "元气" | "活泼" => "元気いっぱいで興奮した様子で",
            "温柔" | "轻柔" | "柔和" => "優しく柔らかな口調で",
            "温暖" | "安慰" | "治愈" => "温かく相手を安心させるように",
            "平静" | "冷静" | "淡定" => "落ち着いた穏やかな口調で",
            "普通" | "正常" | "中性" | "自然" => "自然で淡々とした口調で",
            "难过" | "悲伤" | "伤心" | "悲痛" => "悲しそうに沈んだ声で",
            "失落" | "沮丧" | "失望" => "がっかりした力のない声で",
            "委屈" | "哭腔" | "快哭了" | "哽咽" => "泣き出しそうに声を震わせながら",
            "生气" | "愤怒" | "恼火" => "怒りを込めて強い口調で",
            "害羞" | "羞涩" | "不好意思" => "照れくさそうに恥ずかしげに",
            "撒娇" | "娇嗔" => "甘えるような可愛らしい口調で",
            "傲娇" => "照れ隠しに少しつっけんどんな口調で",
            "惊讶" | "吃惊" | "震惊" => "驚いて思わず声を上げるように",
            "惊喜" => "思いがけない喜びに声を弾ませて",
            "害怕" | "恐惧" | "恐慌" => "怯えて震える声で",
            "紧张" | "不安" | "焦虑" => "緊張して不安そうに",
            "着急" | "急切" | "焦急" => "焦って急き込むように",
            "期待" => "わくわくした様子で",
            "开心地笑" | "带着笑意" | "带着微笑" | "微笑" | "带笑" => {
                "微笑みながら"
            }
            "调皮" | "俏皮" => "いたずらっぽく楽しげに",
            "严肃" | "认真" => "真剣な口調で",
            "疲惫" | "疲倦" | "困倦" | "困" => "眠そうに疲れた声で",
            "冷淡" | "冷漠" => "そっけない冷たい口調で",
            "无奈" => "困ったように諦め気味に",
            "耳语" | "低语" | "悄悄话" => "ささやくように",
            "轻声" | "小声" | "声音轻一点" => "声を抑えて静かに",
            "大声" | "响亮" => "大きくはっきりした声で",
            "慢速" | "慢慢" | "慢一点" | "语速慢" | "语速稍慢" | "语速慢一点" | "语速放慢" => {
                "ゆっくりと"
            }
            "快速" | "快一点" | "语速快" | "语速稍快" | "语速快一点" => "早口で",
            _ => return None,
        };
        phrases.push(format!("{degree}{style}"));
    }
    (!phrases.is_empty()).then(|| format!("{}話す", phrases.join("、")))
}

#[test]
fn delivery_precedence() {
    use serde_json::json;
    let mut opts = json!({"emotion_text":"很开心又温柔","instructions":"ignored"});
    apply(&mut opts).unwrap();
    assert_eq!(
        opts,
        json!({"style_caption":"とても明るく嬉しそうに、優しく柔らかな口調で話す"})
    );
    assert_eq!(caption("不要生气"), None);
    let mut opts = json!({"style_caption":"quiet","emotion_text":"开心"});
    apply(&mut opts).unwrap();
    assert_eq!(opts, json!({"style_caption":"quiet"}));
}
