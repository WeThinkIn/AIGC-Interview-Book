# LCR 186. 文物朝代判断

[力扣中国站原题](https://leetcode.cn/problems/bu-ke-pai-zhong-de-shun-zi-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

五个朝代编号中零代表未知，判断能否补成连续五个不同朝代。

## 检查非零编号是否互异且跨度小于五

略过零，若其余编号重复则直接失败。再检查最大已知编号和最小已知编号之差是否至多为四。

## 为什么成立

连续五个整数必须互异且跨度为四。若已知编号互异且跨度不超过四，就可以把它们放进一个合法的五项区间，缺少的位置正好由未知编号填充。

## Python 3 实现

```python
class Solution:
    def checkDynasty(self, places):
        used = set()
        for x in places:
            if x:
                if x in used:
                    return False
                used.add(x)
        return not used or max(used) - min(used) < 5
```

时间为 O(1)，辅助空间为 O(1)。

## 边界与验证

所有编号都为零也可行，应在读取最大最小值前处理空集合。输入长度固定为五。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
