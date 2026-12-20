# 76. 最小覆盖子串

Hot 100 · 第 12 题 · 子串

困难 · 算法 · [原题](https://leetcode.cn/problems/minimum-window-substring/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../239/README.md) · [下一题](../53/README.md)

在文本 s 中找最短连续片段，使它按重数覆盖模式串 t 中的全部字符。

**数据范围与要求**　两个字符串各含 1 到 100,000 个英文字母。区分大小写，重复字母的数量也要满足。无解返回空串，有解时最短覆盖唯一。

Python 3 本次推荐[对照解](alternative.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/minimum-window-substring/submissions/764027333/) | 268/268 | 77 ms | 57.79% | 19.6 MB | 35.18% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/minimum-window-substring/submissions/764032186/) | 268/268 | 28 ms | 100.00% | 19.3 MB | 98.66% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/minimum-window-substring/submissions/764170570/) | 268/268 | 2 ms | 85.83% | 11.1 MB | 92.90% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/minimum-window-substring/submissions/764233315/) | 268/268 | 3 ms | 82.34% | 13.8 MB | 5.06% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/minimum-window-substring/submissions/764170622/) | 268/268 | 3 ms | 95.14% | 44.6 MB | 97.79% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/minimum-window-substring/submissions/764233349/) | 268/268 | 5 ms | 82.57% | 45.7 MB | 54.91% |

</div>

## 缺少的字符份数归零后再收缩

缺口表从 t 的频次开始递减，负数表示多余。只在加入仍有缺口的字符时减少总缺口。全部凑齐后，左端跳过无关或多余的字符，记录当前答案，再主动移走一个必需字符。

### 手推一例

输入为 `s = "ABCAAZ"`，`t = "AAC"`。

输出 `"CAA"`。

需要两个 A 和一个 C。第一次覆盖时窗口是 ABCA，去掉最左的 A 后数量不足。读到下一个 A 时，去掉多余的 B 就能得到长度为 3 的 CAA，已等于目标串长度。

### 为什么成立

第一次停下的左端不可再右移，否则会缺少该字符。这样得到当前右端的最短覆盖区间。继续保留这个左端只会使下一轮更长，所以可以移除它并寻找下一个覆盖。d 为模式串不同字符数。

时间复杂度为 `期望 O(n + m)`，辅助空间为 `O(d) 加返回子串`。

### 边界条件

若 t 为 AAB，只有一个 A 的窗口仍然不够。右端采用开区间，长度应为 end−left。

### 如何选解法

若目标串只涉及几个字母，过滤掉其他位置可以减少窗口移动时的判断。代价是保存相关字符的原始下标，用来恢复真实子串长度。如果大部分字符都相关，直接在原串上移动左右端点会更省空间。

### Python 3 · 基础解

```python
from collections import Counter


class Solution:
    def minWindow(self, s: str, t: str) -> str:
        if not t or len(t) > len(s):
            return ""
        need = Counter(t)
        missing, left = len(t), 0
        start, size = 0, len(s) + 1
        for end, char in enumerate(s, 1):
            if char not in need:
                continue
            if need[char] > 0:
                missing -= 1
            need[char] -= 1
            if missing:
                continue
            while s[left] not in need or need[s[left]] < 0:
                if s[left] in need:
                    need[s[left]] += 1
                left += 1
            if end - left < size:
                start, size = left, end - left
            need[s[left]] += 1
            left += 1
            missing += 1
        return s[start : start + size] if size <= len(s) else ""
```

## 用定长计数表维护窗口缺口

正计数表示仍缺多少个字符，负计数表示多出来的数量。缺口清零就向右收缩左边界，直到左边字符不可再删。若窗口已和目标等长，立即结束。

每次只去掉计数富余的字符，得到当前右端点下最短的覆盖窗口。之后再移去一个必需字符，等待后续右端点补齐。

时间为 O(|s|+|t|)，辅助空间为 O(1) 固定字符集。题目只含英文字母，直接用字符编码索引。若输入允许任意 Unicode，改用字典。

### Python 3 · 对照解

```python
class Solution:
    def minWindow(self, s, t):
        if len(s) < len(t) or not t:
            return ""
        need = [0] * 128
        for c in t:
            need[ord(c)] += 1
        left = best = 0
        minimum = len(s) + 1
        missing = len(t)
        for end, c in enumerate(s, 1):
            i = ord(c)
            if need[i] > 0:
                missing -= 1
            need[i] -= 1
            if missing:
                continue
            j = ord(s[left])
            while need[j] < 0:
                need[j] += 1
                left += 1
                j = ord(s[left])
            if end - left < minimum:
                best, minimum = left, end - left
                if minimum == len(t):
                    break
            need[j] += 1
            left += 1
            missing = 1
        return "" if minimum > len(s) else s[best : best + minimum]
```

## C++ 与 Java 的实现细节

差额表同时记录还缺多少字符以及哪些字符已有富余。缺额为零时不断缩小左边界，只在结束后切出一次子串。时间 O(m+n)，固定字符集空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    string minWindow(string s, string t) {
        int need[128] = {};
        for (char c : t) need[c]++;
        int missing = t.size(), l = 0, at = -1, best = INT_MAX;
        for (int r = 0; r < s.size(); r++) {
            if (need[s[r]]-- > 0) missing--;
            while (missing == 0) {
                if (r - l + 1 < best) {
                    best = r - l + 1;
                    at = l;
                }
                if (++need[s[l++]] > 0) missing++;
            }
        }
        return at < 0 ? "" : s.substr(at, best);
    }
};
```

## C++ · 只让目标中出现的字符进入候选窗口

先过滤出属于目标字符集的下标。窗口在这些下标之间伸缩，匹配时仍按原串坐标计算长度。只记录每种字符是否已达到所需数量，重复字符要达到完整配额才能计入。时间 O(m+n)，辅助空间 O(m)，m 为原串长度，适合原串含大量无关字符的场景。

### C++ · 对照解

```cpp
class Solution {
public:
    string minWindow(string s, string t) {
        int required[128] = {}, freq[128] = {}, want = 0, have = 0;
        for (unsigned char c : t)
            if (required[c]++ == 0) ++want;
        if (!want) return "";
        vector<int> indices;
        int best = s.size() + 1, pos = -1, head = 0;
        for (int r = 0; r < s.size(); ++r) {
            unsigned char c = s[r];
            if (!required[c]) continue;
            indices.push_back(r);
            if (++freq[c] == required[c]) ++have;
            while (have == want) {
                int l = indices[head++];
                if (r - l + 1 < best) {
                    best = r - l + 1;
                    pos = l;
                }
                unsigned char old = s[l];
                if (freq[old]-- == required[old]) --have;
            }
        }
        return pos < 0 ? "" : s.substr(pos, best);
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public String minWindow(String s, String t) {
        int[] need = new int[128];
        for (int i = 0; i < t.length(); i++) need[t.charAt(i)]++;
        int missing = t.length(), l = 0, at = -1, best = Integer.MAX_VALUE;
        for (int r = 0; r < s.length(); r++) {
            if (need[s.charAt(r)]-- > 0)
                missing--;
            while (missing == 0) {
                if (r - l + 1 < best) {
                    best = r - l + 1;
                    at = l;
                }
                if (++need[s.charAt(l++)] > 0)
                    missing++;
            }
        }
        return at < 0 ? "" : s.substring(at, at + best);
    }
}
```

## Java · 只让目标中出现的字符进入候选窗口

先过滤出属于目标字符集的下标。窗口在这些下标之间伸缩，匹配时仍按原串坐标计算长度。只记录每种字符是否已达到所需数量，重复字符要达到完整配额才能计入。时间 O(m+n)，辅助空间 O(m)，m 为原串长度，适合原串含大量无关字符的场景。

### Java · 对照解

```java
class Solution {
    public String minWindow(String s, String t) {
        int[] required = new int[128], freq = new int[128], indices = new int[s.length()];
        int want = 0, have = 0, size = 0;
        for (int i = 0; i < t.length(); i++)
            if (required[t.charAt(i)]++ == 0) want++;
        if (want == 0) return "";
        int best = s.length() + 1, pos = -1, head = 0;
        for (int r = 0; r < s.length(); r++) {
            char c = s.charAt(r);
            if (required[c] == 0) continue;
            indices[size++] = r;
            if (++freq[c] == required[c]) have++;
            while (have == want) {
                int l = indices[head++];
                if (r - l + 1 < best) {
                    best = r - l + 1;
                    pos = l;
                }
                char old = s.charAt(l);
                if (freq[old]-- == required[old]) have--;
            }
        }
        return pos < 0 ? "" : s.substring(pos, pos + best);
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 46 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 12,420 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 76` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
