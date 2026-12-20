# 411. 最短独占单词缩写

困难 · 算法 · [原题](https://leetcode.cn/problems/minimum-unique-word-abbreviation/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../410/README.md) · [下一题](../412/README.md)

求目标词独有的最短缩写，连续省略的一个数字段按一项计长。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0400-0499/0411.Minimum%20Unique%20Word%20Abbreviation/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 将独占缩写转成差异位置的覆盖问题

将每个同长词和目标词不同的位置写成位掩码。若保留字母的掩码与某个差异集合没有交集，就从该集合任选一个位置加入保留集，递归比较代价。

### 为什么成立

区分一个同长词必须保留至少一处不同字符，这也是充分条件。代价为保留字母数加省略段数，继续增加保留字符不会降低代价，所以可按当前最优值剪枝。

时间复杂度为 `O(nd+d·2ⁿ)，d 为同长单词数，另计筛选词典的开销`，辅助空间为 `O(d+2ⁿ)`。

### 边界条件

词长不同天然可区分。没有同长词时只写全长即可。十以上的数字仍只算一个缩写段。

### Python 3

```python
class Solution:
    def minAbbreviation(self, target, dictionary):
        n = len(target)
        diff = set()
        for w in dictionary:
            if len(w) == n:
                diff.add(sum(1 << i for i, c in enumerate(w) if c != target[i]))
        if not diff:
            return str(n)
        patterns = sorted(diff, key=int.bit_count)
        allbits = (1 << n) - 1
        best = n
        keep = allbits
        seen = set()

        def visit(mask):
            nonlocal keep, best
            if mask in seen:
                return
            seen.add(mask)
            gap = allbits ^ mask
            cost = mask.bit_count() + (gap & ~(gap << 1)).bit_count()
            if cost >= best:
                return
            for d in patterns:
                if not d & mask:
                    while d:
                        bit = d & -d
                        visit(mask | bit)
                        d -= bit
                    return
            best, keep = cost, mask

        visit(0)
        out = []
        cnt = 0
        for i, c in enumerate(target):
            if keep >> i & 1:
                if cnt:
                    out.append(str(cnt))
                cnt = 0
                out.append(c)
            else:
                cnt += 1
        if cnt:
            out.append(str(cnt))
        return "".join(out)
```

## C++ 与 Java 的实现细节

把每个同长词与目标不同的位置压成掩码，独占缩写必须在每个差异集合中至少保留一个字母。搜索中任选一个尚未命中的差异集合分支，保留字母数加省略段数达到已知最优时停止。长度 n、词典规模 d 时，最坏时间 O((n+d)·2^n+nd)，空间 O(2^n+d)。

### C++

```cpp
class Solution {
public:
    string minAbbreviation(string target, vector<string>& dictionary) {
        int n = target.size(), all = (1 << n) - 1, keep = all, best = n;
        vector<int> masks;
        for (auto& word : dictionary)
            if (word.size() == n) {
                int mask = 0;
                for (int i = 0; i < n; i++)
                    if (word[i] != target[i]) mask |= 1 << i;
                masks.push_back(mask);
            }
        if (masks.empty()) return to_string(n);
        vector<char> seen(1 << n);
        auto search = [&](auto&& self, int mask) -> void {
            if (seen[mask]) return;
            seen[mask] = 1;
            int gap = all ^ mask;
            int cost = __builtin_popcount(mask) + __builtin_popcount(gap & ~(gap << 1));
            if (cost >= best) return;
            for (int d : masks)
                if (!(d & mask)) {
                    for (int r = d; r; r &= r - 1)
                        self(self, mask | (r & -r));
                    return;
                }
            keep = mask;
            best = cost;
        };
        search(search, 0);
        string ans;
        int run = 0;
        for (int i = 0; i < n; i++) {
            if ((keep >> i) & 1) {
                if (run) ans += to_string(run);
                ans += target[i];
                run = 0;
            } else
                run++;
        }
        if (run) ans += to_string(run);
        return ans;
    }
};
```

### Java

```java
class Solution {
    private void search(int mask, int all, List<Integer> masks, boolean[] seen, int[] best) {
        if (seen[mask]) return;
        seen[mask] = true;
        int gap = all ^ mask, cost = Integer.bitCount(mask) + Integer.bitCount(gap & ~(gap << 1));
        if (cost >= best[0]) return;
        for (int d : masks)
            if ((d & mask) == 0) {
                for (int r = d; r != 0; r &= r - 1)
                    search(mask | (r & -r), all, masks, seen, best);
                return;
            }
        best[0] = cost;
        best[1] = mask;
    }
    public String minAbbreviation(String target, String[] dictionary) {
        int n = target.length(), all = (1 << n) - 1;
        List<Integer> masks = new ArrayList<>();
        for (String word : dictionary)
            if (word.length() == n) {
                int mask = 0;
                for (int i = 0; i < n; i++)
                    if (word.charAt(i) != target.charAt(i)) mask |= 1 << i;
                masks.add(mask);
            }
        if (masks.isEmpty()) return Integer.toString(n);
        int[] best = {n, all};
        search(0, all, masks, new boolean[1 << n], best);
        StringBuilder ans = new StringBuilder();
        int run = 0;
        for (int i = 0; i < n; i++) {
            if ((best[1] >> i & 1) != 0) {
                if (run > 0) ans.append(run);
                ans.append(target.charAt(i));
                run = 0;
            } else
                run++;
        }
        if (run > 0) ans.append(run);
        return ans.toString();
    }
}
```

## 本地复核

Python 3 通过 91 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
