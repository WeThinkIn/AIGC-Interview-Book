# 401. 二进制手表

[力扣中国站原题](https://leetcode.cn/problems/binary-watch/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/binary-watch/submissions/764047811/)已核对 11/11 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 10.92%。 [查看同语言对比](../../官方判题.md)

给定点亮的指示灯总数，返回二进制手表可能显示的所有时间。

## 枚举合法时间并计算置位数

分别枚举十二种小时与六十种分钟，二进制表示中的 1 各对应一盏亮灯。筛选两部分亮灯数之和。

## 为什么成立

枚举范围恰好覆盖一天内所有不同的十二小时制显示，每个合法时间只对应一种二进制表示。

## Python 3 实现

```python
class Solution:
    def readBinaryWatch(self, turnedOn):
        return [
            f"{h}:{m:02d}"
            for h in range(12)
            for m in range(60)
            if h.bit_count() + m.bit_count() == turnedOn
        ]
```

时间为 O(1)，共 720 个候选，辅助空间为 O(1)，不计输出。

## 边界与验证

分钟须补足两位，小时不补零。灯数太多时结果为空。

本地通过 2 组公开输入和 11 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
