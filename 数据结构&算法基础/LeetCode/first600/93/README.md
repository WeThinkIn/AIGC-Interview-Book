# 93. 复原 IP 地址

中等 · 算法 · [原题](https://leetcode.cn/problems/restore-ip-addresses/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../92/README.md) · [下一题](../94/README.md)

在纯数字字符串中插入三个点，恢复出所有合法的 IPv4 地址。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/restore-ip-addresses/submissions/764036172/) | 146/146 | 1 ms | 64.71% | 19.1 MB | 73.42% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/restore-ip-addresses/submissions/764158509/) | 146/146 | 0 ms | 100.00% | 18.9 MB | 99.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用剩余位数和段数同时剪枝

每个片段长度在一到三位之间。若剩余长度不可能恰好分给剩余各段，立刻回退。三位数按字典序与 255 比较，以零开头的片段只尝试单个零。

### 为什么成立

每个合法地址唯一对应四个片段长度。所有可行长度均被检查，剪枝只排除无法满足长度、范围或前导零限制的片段。

时间复杂度为 `至多 O(3⁴) 个长度组合`，辅助空间为 `O(1)，不含输出`。

### 边界条件

0000 的唯一结果为 0.0.0.0。切完四段时必须同时消耗完整输入。

### Python 3 · 基础解

```python
class Solution:
    def restoreIpAddresses(self, s: str) -> list[str]:
        result, pieces = [], []
        n = len(s)

        def visit(i, slots):
            if not slots <= n - i <= 3 * slots:
                return
            if not slots:
                result.append(".".join(pieces))
                return
            for end in range(i + 1, min(i + 3, n) + 1):
                part = s[i:end]
                if len(part) == 3 and part > "255":
                    break
                pieces.append(part)
                visit(end, slots - 1)
                pieces.pop()
                if s[i] == "0":
                    break

        visit(0, 4)
        return result
```

## 用剩余段长直接限定三处分隔点

依次确定前三个段的结尾。每层循环先根据剩余段数和三位上限收紧范围，第四段由最后一个断点唯一确定。

循环上下界同时保证当前段和剩余各段都能取得合法长度。每组断点对应唯一切分，再检查前导零和数值范围即可。

时间为 O(1)，至多检查二十七组三个断点，辅助空间为 O(1)，不计结果。三位段用同长字典序与 255 比较。整串超过十二位时没有可行切法。

### Python 3 · 对照解

```python
class Solution:
    def restoreIpAddresses(self, s):
        n = len(s)
        if n < 4 or n > 12:
            return []

        def valid(x):
            return len(x) == 1 or (x[0] != "0" and (len(x) == 2 or x <= "255"))

        ans = []
        for i in range(max(1, n - 9), min(3, n - 3) + 1):
            a = s[:i]
            if not valid(a):
                continue
            for j in range(max(i + 1, n - 6), min(i + 3, n - 2) + 1):
                b = s[i:j]
                if not valid(b):
                    continue
                for k in range(max(j + 1, n - 3), min(j + 3, n - 1) + 1):
                    c, d = s[j:k], s[k:]
                    if valid(c) and valid(d):
                        ans.append(".".join((a, b, c, d)))
        return ans
```

## C++ 与 Java 的实现细节

每段最多三位，当前段为零时只允许单字符。剩余字符不足或超出余下段容量时立即剪枝。固定四段的搜索空间至多 3⁴ 种长度组合。

### C++

```cpp
class Solution {
public:
    vector<string> restoreIpAddresses(string s) {
        vector<string> out;
        string cur;
        int n = s.size();
        auto visit = [&](auto&& self, int i, int left) -> void {
            if (n - i < left || n - i > 3 * left) return;
            if (!left) {
                out.push_back(cur);
                return;
            }
            int val = 0, k = cur.size();
            if (k) cur += '.';
            for (int j = i; j < n && j < i + 3; j++) {
                val = val * 10 + s[j] - '0';
                if (val > 255) break;
                cur += s[j];
                self(self, j + 1, left - 1);
                if (!val) break;
            }
            cur.resize(k);
        };
        visit(visit, 0, 4);
        return out;
    }
};
```

### Java

```java
class Solution {
    private void visit(String s, int i, int left, StringBuilder cur, List<String> out) {
        if (s.length() - i < left || s.length() - i > 3 * left)
            return;
        if (left == 0) {
            out.add(cur.toString());
            return;
        }
        int val = 0, k = cur.length();
        if (k != 0)
            cur.append('.');
        for (int j = i; j < s.length() && j < i + 3; j++) {
            val = val * 10 + s.charAt(j) - '0';
            if (val > 255)
                break;
            cur.append(s.charAt(j));
            visit(s, j + 1, left - 1, cur, out);
            if (val == 0)
                break;
        }
        cur.setLength(k);
    }
    public List<String> restoreIpAddresses(String s) {
        List<String> out = new ArrayList<>();
        visit(s, 0, 4, new StringBuilder(), out);
        return out;
    }
}
```

## 本地复核

基础解 通过 3 + 100 组、对照解 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
