# 267. 回文排列 II

中等 · 算法 · [原题](https://leetcode.cn/problems/palindrome-permutation-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../266/README.md) · [下一题](../268/README.md)

生成给定字符串所有不同的回文排列。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0267.Palindrome%20Permutation%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 只排列半串，再镜像补全

确定唯一可选的中心字符，再把每种字符的可用数量减半。按剩余数量递归填写左半串，完成时拼上中心和逆序左半串。

### 为什么成立

任意回文都由左半串和唯一的中心选择决定。每层按字符种类选择，重复字符不会导致重复分支。

时间复杂度为 `O(uP+nR)，P 为访问的前缀数，R 为回文数，u 为不同字符数`，辅助空间为 `O(n)，不计输出`。

### 边界条件

多于一种奇数频次时没有解。长度为一时左半为空，仍要输出中心字符。

### Python 3

```python
from collections import Counter


class Solution:
    def generatePalindromes(self, s):
        counts = Counter(s)
        mid = "".join(c for c, v in counts.items() if v % 2)
        if len(mid) > 1:
            return []
        pairs = {c: v // 2 for c, v in counts.items() if v >= 2}
        half = len(s) // 2
        ans = []
        cur = []

        def dfs():
            if len(cur) == half:
                left = "".join(cur)
                ans.append(left + mid + left[::-1])
                return
            for c in pairs:
                if pairs[c]:
                    pairs[c] -= 1
                    cur.append(c)
                    dfs()
                    cur.pop()
                    pairs[c] += 1

        dfs()
        return ans
```

## C++ 与 Java 的实现细节

先判断奇数频次的字符是否超过一个。把一半字符排成互不重复的排列，再镜像到右侧，唯一可能的奇数字符留在中间。若有 K 个结果，时间 O(n(K+1))，不计结果空间 O(n)。

### C++

```cpp
class Solution {
public:
    vector<string> generatePalindromes(string s) {
        int cnt[128] = {};
        for (char c : s)
            cnt[c]++;
        string half, mid;
        for (int i = 0; i < 128; i++) {
            if (cnt[i] % 2) mid += (char)i;
            half.append(cnt[i] / 2, (char)i);
        }
        if (mid.size() > 1) return {};
        vector<string> out;
        do {
            out.push_back(half + mid + string(half.rbegin(), half.rend()));
        } while (next_permutation(half.begin(), half.end()));
        return out;
    }
};
```

### Java

```java
class Solution {
    private void dfs(int i, int[] count, char[] buf, List<String> out) {
        if (i == buf.length / 2) {
            out.add(new String(buf));
            return;
        }
        for (int c = 0; c < 128; c++)
            if (count[c] >= 2) {
                count[c] -= 2;
                buf[i] = buf[buf.length - 1 - i] = (char) c;
                dfs(i + 1, count, buf, out);
                count[c] += 2;
            }
    }
    public List<String> generatePalindromes(String s) {
        int[] count = new int[128];
        for (int i = 0; i < s.length(); i++)
            count[s.charAt(i)]++;
        char[] out = new char[s.length()];
        int odds = 0;
        List<String> all = new ArrayList<>();
        for (int i = 0; i < 128; i++)
            if (count[i] % 2 == 1) {
                if (++odds > 1) return all;
                out[s.length() / 2] = (char) i;
            }
        dfs(0, count, out, all);
        return all;
    }
}
```

## 本地复核

Python 3 通过 363 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
