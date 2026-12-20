# 412. Fizz Buzz

[力扣中国站原题](https://leetcode.cn/problems/fizz-buzz/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/fizz-buzz/submissions/764159839/)已核对 8/8 个用例。运行时间 1 ms，击败 **41.86%**，内存 19.4 MB，击败 52.40%。 [查看同语言对比](../../官方判题.md)

依次输出从一到 n 的字符串，按是否被三和五整除替换为相应单词。

## 按两个整除条件独立追加单词

对每个数字分别检查两个整除条件，按规定次序追加 Fizz 和 Buzz，若没有追加则转为十进制字符串。

## 为什么成立

每个条件独立决定一个单词是否出现，两者同时成立时自然得到拼接结果，四种情况互相完备。

## Python 3 实现

```python
class Solution:
    def fizzBuzz(self, n):
        out = []
        for i in range(1, n + 1):
            name = ""
            if i % 3 == 0:
                name = "Fizz"
            if i % 5 == 0:
                name += "Buzz"
            out.append(name or str(i))
        return out
```

时间为 O(n)，按题设定宽整数计，辅助空间为 O(1)，不计输出。

## 对照实现 · 用十五项周期表分派输出

预先按模十五的余数记录应该输出的单词，空位则转成当前数字。

三和五的最小公倍数是十五，每十五个数的两种整除关系完全重复。一个周期即可决定所有替换。

时间为 O(n) 次查表，另计数字转字符串开销，辅助空间为 O(1)，不计返回值。余数零对应同时整除三和五，输出合并后的字符串。

```python
class Solution:
    def fizzBuzz(self, n):
        pattern = (
            "FizzBuzz",
            "",
            "",
            "Fizz",
            "",
            "Buzz",
            "Fizz",
            "",
            "",
            "Fizz",
            "Buzz",
            "",
            "Fizz",
            "",
            "",
        )
        return [pattern[i % 15] or str(i) for i in range(1, n + 1)]
```

## 边界与验证

两个判断都要执行。使用互斥分支会漏掉十五的倍数。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
