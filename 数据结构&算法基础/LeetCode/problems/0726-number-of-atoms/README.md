# 726. 原子的数量

[力扣中国站原题](https://leetcode.cn/problems/number-of-atoms/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/number-of-atoms/submissions/764155358/)已核对 39/39 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 46.91%。 [查看同语言对比](../../官方判题.md)

将含多层括号和下标的化学式展开，按元素名字典序汇总出现次数。

## 逆序解析并累乘外层倍数

逆序读取，使元素或括号组的乘数先于主体出现。进入右括号保存外层倍率并乘上本组系数，遇到左括号恢复；元素只在读到名称时累计一次。

## 为什么成立

读取任意元素时，尚未退出的括号组恰好是包围它的所有组。把这些倍率与自身下标相乘就是该元素贡献，无需逐层复制内部频次表。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def countOfAtoms(self, formula):
        counts = Counter()
        scale = 1
        saved = []
        number = 0
        power = 1
        i = len(formula) - 1
        while i >= 0:
            c = formula[i]
            if c.isdigit():
                number += int(c) * power
                power *= 10
            else:
                if c == ")":
                    saved.append(scale)
                    scale *= number or 1
                elif c == "(":
                    scale = saved.pop()
                else:
                    end = i + 1
                    while formula[i].islower():
                        i -= 1
                    counts[formula[i:end]] += scale * (number or 1)
                number = 0
                power = 1
            i -= 1
        return "".join(
            x + (str(counts[x]) if counts[x] > 1 else "") for x in sorted(counts)
        )
```

时间为 O(L+d log d)，L 为公式长度，d 为不同元素数，按短元素名估计，辅助空间为 O(L)。

## 边界与验证

连续数字按十进制低位到高位累加。数量为一时省略，元素的多个小写字母必须与前导大写字母一起读取。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 哈希表 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
