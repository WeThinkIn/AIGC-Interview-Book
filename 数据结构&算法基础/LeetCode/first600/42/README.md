# 42. 接雨水

困难 · 算法 · [原题](https://leetcode.cn/problems/trapping-rain-water/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../41/README.md) · [下一题](../43/README.md)

计算一维柱状地形下雨后可以积存的总水量，每根柱子的宽度为一。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/trapping-rain-water/submissions/764027173/) | 326/326 | 7 ms | 86.81% | 20.8 MB | 58.29% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/trapping-rain-water/submissions/764168903/) | 326/326 | 0 ms | 100.00% | 25.4 MB | 88.81% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/trapping-rain-water/submissions/764168958/) | 326/326 | 1 ms | 86.22% | 47.2 MB | 42.60% |

</div>

## 按两侧已知最高墙中较低的一侧结算

左右指针外侧是已经结算的柱子，分别维护两侧已知最高墙。若左侧高度更低，处理左指针，否则处理右指针。新柱子抬高本侧墙时贡献零。

### 为什么成立

处理左侧时，右侧已经存在不低于左墙的阻挡。新柱低于左墙时，水面由左墙决定。若新柱更高，它无法在自身上方积水。处理右侧同理。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

面积按每个位置的水深相加。只用左右相邻柱的高度会漏掉长凹槽中间的水。

### Python 3

```python
class Solution:
    def trap(self, height: list[int]) -> int:
        left, right = 0, len(height) - 1
        low = high = total = 0
        while left <= right:
            if low <= high:
                value = height[left]
                low = max(low, value)
                total += low - value
                left += 1
            else:
                value = height[right]
                high = max(high, value)
                total += high - value
                right -= 1
        return total
```

## C++ 与 Java 的实现细节

两端相向扫描，总是结算当前较低一侧的积水。另一侧已存在足够高的挡板，本侧看到的最大高度即可确定贡献。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int trap(vector<int>& height) {
        int l = 0, r = height.size() - 1, left = 0, right = 0, total = 0;
        while (l < r) {
            if (height[l] <= height[r]) {
                left = max(left, height[l]);
                total += left - height[l++];
            } else {
                right = max(right, height[r]);
                total += right - height[r--];
            }
        }
        return total;
    }
};
```

### Java

```java
class Solution {
    public int trap(int[] height) {
        int l = 0, r = height.length - 1, left = 0, right = 0, total = 0;
        while (l < r) {
            if (height[l] <= height[r]) {
                left = Math.max(left, height[l]);
                total += left - height[l++];
            } else {
                right = Math.max(right, height[r]);
                total += right - height[r--];
            }
        }
        return total;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
