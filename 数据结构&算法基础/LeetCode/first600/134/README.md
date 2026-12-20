# 134. 加油站

中等 · 算法 · [原题](https://leetcode.cn/problems/gas-station/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../133/README.md) · [下一题](../135/README.md)

从空油箱出发绕行一周，返回可行的加油站编号，无解时返回 −1。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/gas-station/submissions/764037894/) | 42/42 | 37 ms | 29.22% | 25.6 MB | 84.07% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/gas-station/submissions/764041699/) | 42/42 | 19 ms | 87.42% | 25.7 MB | 50.99% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在最低前缀和之后出发

累计全程油量盈余，也累计从候选起点出发的盈余。一旦后者变负，就改从下一站出发并重新累计。

### 为什么成立

每次更换起点时都找到了更小的全局前缀和。最终起点之后的任意一段前缀盈余非负，绕过终点后的盈余还会加上非负的全程总量。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

局部亏损只淘汰当前一段。全程总量为负才说明任何起点都无法完成一圈。

### Python 3 · 基础解

```python
class Solution:
    def canCompleteCircuit(self, gas, cost):
        total = current = start = 0
        for i, (g, c) in enumerate(zip(gas, cost)):
            delta = g - c
            total += delta
            current += delta
            if current < 0:
                start = i + 1
                current = 0
        return start if total >= 0 else -1
```

## 先判总量，再找最小前缀

先检查汽油总量，油量不足就结束。否则按加油量减消耗量累加，记录前缀余额最低时已走过的站数。

从最低前缀后出发，到末尾任意一段的净收益都非负。绕回开头后，前缀差上再加非负的全程净收益，仍不会缺油。

时间为 O(n)，辅助空间为 O(1)。把空前缀的余额零也纳入比较。只在严格更小时更新，因此总量非负时不会选到数组末尾之外。

### Python 3 · 对照解

```python
from itertools import accumulate
from operator import sub


class Solution:
    def canCompleteCircuit(self, gas, cost):
        if sum(gas) < sum(cost):
            return -1
        start = low = 0
        for i, balance in enumerate(accumulate(map(sub, gas, cost)), 1):
            if balance < low:
                low, start = balance, i
        return start
```

## C++ 与 Java 的实现细节

当前油量首次为负时，从这一段内部起步也无法跨过相同终点，因此直接改到下一站。总油量足够时剩下的起点可行。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int canCompleteCircuit(vector<int>& gas, vector<int>& cost) {
        int total = 0, tank = 0, start = 0;
        for (int i = 0; i < gas.size(); i++) {
            int a = gas[i] - cost[i];
            total += a;
            tank += a;
            if (tank < 0) {
                tank = 0;
                start = i + 1;
            }
        }
        return total < 0 ? -1 : start;
    }
};
```

### Java

```java
class Solution {
    public int canCompleteCircuit(int[] gas, int[] cost) {
        int total = 0, tank = 0, start = 0;
        for (int i = 0; i < gas.length; i++) {
            int a = gas[i] - cost[i];
            total += a;
            tank += a;
            if (tank < 0) {
                tank = 0;
                start = i + 1;
            }
        }
        return total < 0 ? -1 : start;
    }
}
```

## 本地复核

基础解 通过 2 + 100 组、对照解 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
