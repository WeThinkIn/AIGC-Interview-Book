# 573. 松鼠模拟

中等 · 算法 · [原题](https://leetcode.cn/problems/squirrel-simulation/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../572/README.md) · [下一题](../574/README.md)

松鼠每次只能携带一颗坚果，求把所有坚果送到树旁的最少移动步数。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0573.Squirrel%20Simulation/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 基准往返路程减去首趟节省

先把每颗坚果都按从树出发再返回计算。第一次出发位置不同，因此比较从树到坚果与从松鼠到坚果的路程差，选节省最多的一颗。

### 为什么成立

只有首趟不从树出发，其余取物次序不改变总距离。所有可能首趟均被比较，扣掉最大差值就是最短路线。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

节省可能为负，不能默认至少为零。无障碍网格中两点最短距离为曼哈顿距离。

### Python 3

```python
class Solution:
    def minDistance(self, height, width, tree, squirrel, nuts):
        def distance(a, b):
            return abs(a[0] - b[0]) + abs(a[1] - b[1])

        total = 0
        saving = None
        for nut in nuts:
            d = distance(tree, nut)
            total += 2 * d
            delta = d - distance(squirrel, nut)
            if saving is None or delta > saving:
                saving = delta
        return total - saving
```

## C++ 与 Java 的实现细节

先按每颗坚果都从树出发再返回来计算总路程。第一颗坚果的去程必须改为从松鼠起点出发，所以选节省量最大的一颗，即使所有节省量都为负数也必须选。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int minDistance(int height, int width, vector<int>& tree, vector<int>& squirrel,
                    vector<vector<int>>& nuts) {
        int total = 0, saving = INT_MIN;
        for (auto& p : nuts) {
            int dist = abs(p[0] - tree[0]) + abs(p[1] - tree[1]);
            int first = abs(p[0] - squirrel[0]) + abs(p[1] - squirrel[1]);
            total += 2 * dist;
            saving = max(saving, dist - first);
        }
        return total - saving;
    }
};
```

### Java

```java
class Solution {
    public int minDistance(int height, int width, int[] tree, int[] squirrel, int[][] nuts) {
        int total = 0, saving = Integer.MIN_VALUE;
        for (int[] p : nuts) {
            int dist = Math.abs(p[0] - tree[0]) + Math.abs(p[1] - tree[1]);
            int first = Math.abs(p[0] - squirrel[0]) + Math.abs(p[1] - squirrel[1]);
            total += 2 * dist;
            saving = Math.max(saving, dist - first);
        }
        return total - saving;
    }
}
```

## 本地复核

Python 3 通过 100 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
