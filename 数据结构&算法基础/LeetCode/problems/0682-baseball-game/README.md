# 682. 棒球比赛

[力扣中国站原题](https://leetcode.cn/problems/baseball-game/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/baseball-game/submissions/764152968/)已核对 39/39 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 20.49%。 [查看同语言对比](../../官方判题.md)

按给定记录操作处理有效得分，返回最终总分。

## 用栈维护尚未作废的得分

普通数字直接入栈，取消操作删除最后一项，加倍与求和从当前栈尾的有效值生成新记录。

## 为什么成立

每一步只依赖当前有效记录的最后一项或两项。按规则更新后，栈内顺序和分数始终与全部有效记录完全一致。

## Python 3 实现

```python
class Solution:
    def calPoints(self, operations):
        stack = []
        for op in operations:
            if op == "+":
                stack.append(stack[-1] + stack[-2])
            elif op == "C":
                stack.pop()
            elif op == "D":
                stack.append(2 * stack[-1])
            else:
                stack.append(int(op))
        return sum(stack)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

负数带有减号，仍是普通分数。只有单独的加号表示求和操作。

本地通过 3 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
