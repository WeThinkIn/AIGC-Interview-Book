# 42. 接雨水

Hot 100 · 第 7 题 · 双指针

困难 · 算法 · [原题](https://leetcode.cn/problems/trapping-rain-water/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [Java 优化实例](../优化实例.md#change-42) · [上一题](../15/README.md) · [下一题](../3/README.md)

计算一维柱状地形下雨后可以积存的总水量，每根柱子的宽度为一。

**数据范围与要求**　最多 20,000 根等宽柱子，至少一根，高度为 0 到 100,000。两端无法蓄水，单柱和双柱的结果都为零。

Python 3 本次推荐[对照解](variant.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/trapping-rain-water/submissions/764027173/) | 326/326 | 7 ms | 86.81% | 20.8 MB | 58.29% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/trapping-rain-water/submissions/764187097/) | 326/326 | 2 ms | 98.97% | 20.8 MB | 58.77% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/trapping-rain-water/submissions/764168903/) | 326/326 | 0 ms | 100.00% | 25.4 MB | 88.81% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/trapping-rain-water/submissions/764231495/) | 326/326 | 2 ms | 26.36% | 25.4 MB | 88.80% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/trapping-rain-water/submissions/764168958/) | 326/326 | 1 ms | 86.22% | 47.2 MB | 42.60% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/trapping-rain-water/submissions/764231542/) | 326/326 | 1 ms | 86.31% | 46.7 MB | 93.72% |

</div>

## 按两侧已知最高墙中较低的一侧结算

左右指针外侧是已经结算的柱子，分别维护两侧已知最高墙。若左侧高度更低，处理左指针，否则处理右指针。新柱子抬高本侧墙时贡献零。

### 手推一例

输入为 `height = [3,0,2,0,4]`。

输出 `7`。

两侧边界分别高 3 和 4，中间三格的最高水位都是 3。减去各自的柱高，蓄水量为 3、1、3，总量为 7。

### 为什么成立

处理左侧时，右侧已经存在不低于左墙的阻挡。新柱低于左墙时，水面由左墙决定。若新柱更高，它无法在自身上方积水。处理右侧同理。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

面积按每个位置的水深相加。只用左右相邻柱的高度会漏掉长凹槽中间的水。

### 如何选解法

在最高柱左边，右侧一定有一根足够高的墙，只需记住从左边扫来的最高值。右半边同理。这样会先多走一遍找最高柱。双指针法把寻找边界和结算水量放到同一轮里。两者都能用常数个变量完成。

### Python 3 · 基础解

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

## Python 3 · 以全局最高墙分隔两次扫描

最高墙左侧的水位只受左侧最高墙限制，右侧同理。分别从两端扫描到最高墙，每次只维护已经经过的最高位置。时间 O(n)，辅助空间 O(1)。

### Python 3 · 对照解

```python
class Solution:
    def trap(self, height: list[int]) -> int:
        if not height:
            return 0
        peak = height.index(max(height))
        water = level = 0
        for i in range(peak):
            x = height[i]
            if x > level:
                level = x
            else:
                water += level - x
        level = 0
        for i in range(len(height) - 1, peak, -1):
            x = height[i]
            if x > level:
                level = x
            else:
                water += level - x
        return water
```

## C++ 与 Java 的实现细节

两端相向扫描，总是结算当前较低一侧的积水。另一侧已存在足够高的挡板，本侧看到的最大高度即可确定贡献。时间 O(n)，空间 O(1)。

### C++ · 基础解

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

## C++ · 以最高柱为界从两端分别结算

最高柱左边的水位只取决于左侧最高值，右边同理。先找到任意一根全局最高柱，沿两侧扫描，累计历史最高值减当前高度。时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    int trap(vector<int>& height) {
        int n = height.size();
        int peak = 0;
        for (int i = 1; i < n; i++)
            if (height[i] > height[peak]) peak = i;
        int level = 0, water = 0;
        for (int i = 0; i < peak; i++) {
            if (height[i] > level)
                level = height[i];
            else
                water += level - height[i];
        }
        level = 0;
        for (int i = n - 1; i > peak; i--) {
            if (height[i] > level)
                level = height[i];
            else
                water += level - height[i];
        }
        return water;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 以最高柱为界从两端分别结算

最高柱左边的水位只取决于左侧最高值，右边同理。先找到任意一根全局最高柱，沿两侧扫描，累计历史最高值减当前高度。时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int trap(int[] height) {
        int n = height.length;
        int peak = 0;
        for (int i = 1; i < n; i++)
            if (height[i] > height[peak]) peak = i;
        int level = 0, water = 0;
        for (int i = 0; i < peak; i++) {
            if (height[i] > level)
                level = height[i];
            else
                water += level - height[i];
        }
        level = 0;
        for (int i = n - 1; i > peak; i--) {
            if (height[i] > level)
                level = height[i];
            else
                water += level - height[i];
        }
        return water;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,279 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 42` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
