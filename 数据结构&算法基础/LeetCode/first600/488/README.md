# 488. 祖玛游戏

困难 · 算法 · [原题](https://leetcode.cn/problems/zuma-game/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../487/README.md) · [下一题](../489/README.md)

每次插入一个球，连续三个及以上同色球会消失并引发连锁消除，求清空球列的最少插入数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/zuma-game/submissions/764052058/) | 57/57 | 667 ms | 38.00% | 40.5 MB | 21.00% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/zuma-game/submissions/764160533/) | 57/57 | 326 ms | 43.00% | 40.2 MB | 23.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 记忆搜索并保留拆对插入

把稳定的球列和排序后的剩余手牌作为状态。尝试把球加入同色连续段，或插到相邻的两个相同球之间阻断过早消除。每次完整模拟连锁变化，再递归求最小步数。

### 为什么成立

同色段内部和两端加入同色球会得到相同结果。孤立插入若既未接触同色球又未拆开相邻同色球，可以推迟到首次与同色球接触或需要阻断合并时再做。保留拆对情形才能涵盖需要延后消除的方案。

时间复杂度为 `最坏 O((h(n+h))ʰ·(n+h)²)，h 为手牌数`，辅助空间为 `O(S(n+h))，S 为缓存状态数`。

### 边界条件

某颜色在球列和手牌中合计不足三个时不可能清空。手牌最多五个，用六作为无解标记。

### Python 3 · 基础解

```python
from functools import lru_cache
import re


class Solution:
    def findMinStep(self, board, hand):
        pattern = re.compile(r"(.)\1{2,}")

        def shrink(text):
            while True:
                short = pattern.sub("", text)
                if short == text:
                    return text
                text = short

        @lru_cache(None)
        def solve(text, bag):
            if not text:
                return 0
            if not bag or any(text.count(c) + bag.count(c) < 3 for c in set(text)):
                return 6
            best = 6
            for j, c in enumerate(bag):
                if j and c == bag[j - 1]:
                    continue
                rest = bag[:j] + bag[j + 1 :]
                for i, ch in enumerate(text):
                    if i and text[i - 1] == c:
                        continue
                    if ch == c or (i and text[i - 1] == ch):
                        after = shrink(text[:i] + c + text[i:])
                        best = min(best, 1 + solve(after, rest))
            return best

        ans = solve(board, "".join(sorted(hand)))
        return ans if ans <= len(hand) else -1
```

## 在插入点两侧局部消除并按颜色下界剪枝

保留同色段前插入和用不同色拆对这两类位置。形成三连时只在缺口两侧向外合并。若某颜色的球不够凑齐三颗就提前停止，否则累计至少还需补的球数。

原盘没有待消除的三连，新三连只能出现在插入点或消除后的接缝。插入同色段内部可等价移到段首，不相邻也不拆对的孤立插入可延迟到与同色相遇时。各颜色必须补足的缺口之和是下界，命中后无须继续枚举。

时间为 O(S·h·b²)，S 为访问状态数，h 为手球数，b 为最大棋盘长度，辅助空间为 O(S·(b+h))。即使插入后不能立即消除，也要保留拆开同色对的选择。手里同色球按排序去重。

### Python 3 · 对照解

```python
from functools import lru_cache


class Solution:
    def findMinStep(self, board, hand):
        def insert(s, i, c):
            if i and s[i - 1] == c:
                return None
            if s[i] != c:
                if not i or s[i] != s[i - 1]:
                    return None
                return s[:i] + c + s[i:]
            if i + 1 == len(s) or s[i + 1] != c:
                return s[:i] + c + s[i:]
            left, right = i, i + 2
            while left and right < len(s) and s[left - 1] == s[right]:
                ch = s[right]
                a, b = left - 1, right + 1
                while a and s[a - 1] == ch:
                    a -= 1
                while b < len(s) and s[b] == ch:
                    b += 1
                if left - a + b - right < 3:
                    break
                left, right = a, b
            return s[:left] + s[right:]

        @lru_cache(None)
        def solve(s, bag):
            if not s:
                return 0
            if not bag:
                return 6
            need = 0
            for c in set(s):
                missing = 3 - s.count(c)
                if missing > 0:
                    if bag.count(c) < missing:
                        return 6
                    need += missing
            best = 6
            for j, c in enumerate(bag):
                if j and c == bag[j - 1]:
                    continue
                rest = bag[:j] + bag[j + 1 :]
                for i in range(len(s)):
                    after = insert(s, i, c)
                    if after is None:
                        continue
                    best = min(best, 1 + solve(after, rest))
                    if best == need:
                        return best
            return best

        ans = solve(board, "".join(sorted(hand)))
        return ans if ans <= len(hand) else -1
```

## C++ 与 Java 的实现细节

把手牌排序后，与消除连锁反应后的棋盘一起作为记忆化搜索的键。相同颜色只试一张。同色段内的等价插入只保留一次，同时允许在相同颜色的两球之间插入另一种颜色，防止过早合并。若有 S 个可达状态，棋盘长度上界为 L、手牌数 H，朴素消除下时间上界 O(SHL³)，缓存空间 O(S(L+H))。

### C++

```cpp
class Solution {
    string shrink(string s) {
        for (int i = 0; i < s.size();) {
            int j = i + 1;
            while (j < s.size() && s[j] == s[i])
                j++;
            if (j - i >= 3) {
                s.erase(i, j - i);
                i = 0;
            } else
                i = j;
        }
        return s;
    }

public:
    int findMinStep(string board, string hand) {
        sort(hand.begin(), hand.end());
        unordered_map<string, int> memo;
        auto dfs = [&](auto&& self, const string& s, const string& h) -> int {
            if (s.empty()) return 0;
            if (h.empty()) return 6;
            string key = s + "|" + h;
            auto it = memo.find(key);
            if (it != memo.end()) return it->second;
            int best = 6;
            for (int j = 0; j < h.size(); j++) {
                char c = h[j];
                if (j && c == h[j - 1]) continue;
                string rest = h.substr(0, j) + h.substr(j + 1);
                for (int i = 0; i < s.size(); i++) {
                    if (i && s[i - 1] == c) continue;
                    if (s[i] != c && (!i || s[i - 1] != s[i])) continue;
                    string t = s.substr(0, i) + c + s.substr(i);
                    best = min(best, 1 + self(self, shrink(t), rest));
                }
            }
            return memo[key] = best;
        };
        int res = dfs(dfs, board, hand);
        return res <= hand.size() ? res : -1;
    }
};
```

### Java

```java
class Solution {
    private String shrink(String s) {
        for (int i = 0; i < s.length();) {
            int j = i + 1;
            while (j < s.length() && s.charAt(j) == s.charAt(i))
                j++;
            if (j - i >= 3) {
                s = s.substring(0, i) + s.substring(j);
                i = 0;
            } else
                i = j;
        }
        return s;
    }
    private int solve(String s, String h, Map<String, Integer> memo) {
        if (s.isEmpty()) return 0;
        if (h.isEmpty()) return 6;
        String key = s + "|" + h;
        Integer known = memo.get(key);
        if (known != null) return known;
        int best = 6;
        for (int j = 0; j < h.length(); j++) {
            char c = h.charAt(j);
            if (j > 0 && c == h.charAt(j - 1)) continue;
            String rest = h.substring(0, j) + h.substring(j + 1);
            for (int i = 0; i < s.length(); i++) {
                if (i > 0 && s.charAt(i - 1) == c) continue;
                if (s.charAt(i) != c && (i == 0 || s.charAt(i - 1) != s.charAt(i))) continue;
                String t = s.substring(0, i) + c + s.substring(i);
                best = Math.min(best, 1 + solve(shrink(t), rest, memo));
            }
        }
        memo.put(key, best);
        return best;
    }
    public int findMinStep(String board, String hand) {
        char[] a = hand.toCharArray();
        Arrays.sort(a);
        int ans = solve(board, new String(a), new HashMap<>());
        return ans <= hand.length() ? ans : -1;
    }
}
```

## 本地复核

基础解 通过 3 + 68 组、对照解 通过 3 + 68 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
