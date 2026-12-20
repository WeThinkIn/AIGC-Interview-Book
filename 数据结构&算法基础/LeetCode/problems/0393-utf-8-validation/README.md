# 393. UTF-8 编码验证

[力扣中国站原题](https://leetcode.cn/problems/utf-8-validation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/utf-8-validation/submissions/764047392/)已核对 54/54 个用例。运行时间 1 ms，击败 **78.38%**，内存 19.6 MB，击败 28.38%。 [查看同语言对比](../../官方判题.md)

按题设的字节前缀规则，判断整数数组能否拆成合法的一至四字节编码。

## 按首字节维护剩余延续字节数

没有待配字节时由首字节高位确定长度。还缺延续字节时，只接受最高两位为 10 的值并把剩余数量减一。

## 为什么成立

每个合法首字节唯一指定所需的后续字节数。只要逐个检查延续位并在结尾恰好清零，整段数据就按规则被完整分割。

## Python 3 实现

```python
class Solution:
    def validUtf8(self, data):
        need = 0
        for b in data:
            if need:
                if b >> 6 != 2:
                    return False
                need -= 1
            elif b < 128:
                continue
            elif b >> 5 == 6:
                need = 1
            elif b >> 4 == 14:
                need = 2
            elif b >> 3 == 30:
                need = 3
            else:
                return False
        return need == 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

题目检查字节前缀结构。结尾仍需延续字节时，即使此前前缀都匹配也须返回假。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
