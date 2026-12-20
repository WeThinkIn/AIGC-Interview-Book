# 475. 供暖器

中等 · 算法 · [原题](https://leetcode.cn/problems/heaters/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../474/README.md) · [下一题](../476/README.md)

所有供暖点半径相同，求能覆盖每栋房屋的最小半径。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/heaters/submissions/764051413/) | 30/30 | 28 ms | 76.73% | 22.1 MB | 75.64% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 取各房屋到最近供暖点距离的最大值

先排序供暖点。对每栋房屋二分查找第一个不在其左侧的点，与前一个点比较距离，求出该房屋的最低半径要求。

### 为什么成立

同一侧的点越远越不可能是最近点。所有房屋要求的最大值既是统一半径的下界，也足以让每栋房屋被自己的最近点覆盖。

时间复杂度为 `O((m+n) log(n+1))，n 为供暖点数量`，辅助空间为 `O(n)，用于排序`。

### 边界条件

房屋超出所有供暖点范围时只有一侧有候选。供暖点与房屋重合时距离为零。

### Python 3

```python
from bisect import bisect_left


class Solution:
    def findRadius(self, houses, heaters):
        heaters.sort()
        best = 0
        for x in houses:
            i = bisect_left(heaters, x)
            left = x - heaters[i - 1] if i else float("inf")
            right = heaters[i] - x if i < len(heaters) else float("inf")
            best = max(best, min(left, right))
        return best
```

## C++ 与 Java 的实现细节

房屋和供暖器按位置排序，房屋向右移动时最近供暖器的下标无需回退。所有最近距离中的最大值就是最小统一半径。时间 O(m log m+n log n)，空间由排序栈决定，会重排两数组。

### C++

```cpp
class Solution {
public:
    int findRadius(vector<int>& houses, vector<int>& heaters) {
        sort(houses.begin(), houses.end());
        sort(heaters.begin(), heaters.end());
        int j = 0, ans = 0;
        for (int x : houses) {
            while (j + 1 < heaters.size() && abs(x - heaters[j + 1]) <= abs(x - heaters[j]))
                j++;
            ans = max(ans, abs(x - heaters[j]));
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int findRadius(int[] houses, int[] heaters) {
        Arrays.sort(houses);
        Arrays.sort(heaters);
        int j = 0, ans = 0;
        for (int x : houses) {
            while (
                j + 1 < heaters.length && Math.abs(x - heaters[j + 1]) <= Math.abs(x - heaters[j]))
                j++;
            ans = Math.max(ans, Math.abs(x - heaters[j]));
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
