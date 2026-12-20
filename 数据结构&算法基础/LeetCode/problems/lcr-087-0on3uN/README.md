# LCR 087. 复原 IP 地址

[力扣中国站原题](https://leetcode.cn/problems/0on3uN/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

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

## 边界与验证

0000 的唯一结果为 0.0.0.0。切完四段时必须同时消耗完整输入。

本地通过 5 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
