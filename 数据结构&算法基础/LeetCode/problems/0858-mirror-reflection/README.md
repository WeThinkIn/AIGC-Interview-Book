# 858. 镜面反射

[力扣中国站原题](https://leetcode.cn/problems/mirror-reflection/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

判断光线在正方形镜面内反射后最早到达哪个角上的接收器。

## 展开镜面后只看最简斜率的奇偶性

将反射看作向相邻镜像房间直线延伸。约分水平与垂直位移后，第一次抵达格点时横向跨越 p/g 个房间，纵向跨越 q/g 个。

## 为什么成立

横跨奇数个房间对应原房间右边，偶数个则回到左边。纵向同理区分上方和下方。约分之后的两个数互质，不能同时为偶数。

## Python 3 实现

```python
from math import gcd


class Solution:
    def mirrorReflection(self, p, q):
        g = gcd(p, q)
        a, b = p // g, q // g
        if a % 2 == 0:
            return 2
        return b % 2
```

时间为 O(log p)，辅助空间为 O(1)。

## 边界与验证

横向为偶数时只能抵达左上角；横向为奇数时纵向奇偶决定是右上角还是右下角。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数学 · 最大公约数 · 数论

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
