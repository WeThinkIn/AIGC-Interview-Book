# 93. 复原 IP 地址

[力扣中国站原题](https://leetcode.cn/problems/restore-ip-addresses/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0001-0100.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/restore-ip-addresses/submissions/764158509/)已核对 146/146 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 99.00%。 [查看同语言对比](../../官方判题.md)

在纯数字字符串中插入三个点，恢复出所有合法的 IPv4 地址。

## 用剩余位数和段数同时剪枝

每个片段长度在一到三位之间。若剩余长度不可能恰好分给剩余各段，立刻回退。三位数按字典序与 255 比较，以零开头的片段只尝试单个零。

## 为什么成立

每个合法地址唯一对应四个片段长度。所有可行长度均被检查，剪枝只排除无法满足长度、范围或前导零限制的片段。

## Python 3 实现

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

时间为 至多 O(3⁴) 个长度组合，辅助空间为 O(1)，不含输出。

## 对照实现 · 用剩余段长直接限定三处分隔点

依次确定前三个段的结尾。每层循环先根据剩余段数和三位上限收紧范围，第四段由最后一个断点唯一确定。

循环上下界同时保证当前段和剩余各段都能取得合法长度。每组断点对应唯一切分，再检查前导零和数值范围即可。

时间为 O(1)，至多检查二十七组三个断点，辅助空间为 O(1)，不计结果。三位段用同长字典序与 255 比较。整串超过十二位时没有可行切法。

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

## 边界与验证

0000 的唯一结果为 0.0.0.0。切完四段时必须同时消耗完整输入。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
