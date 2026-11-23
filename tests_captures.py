from capture_image import capture_image

for i in range (7500,12500,500): #ExposureTime
	for j in range (50, 100, 5): #AnalogueGain (0.0 -> 25.0)
				capture_image(i,j/10)
print("======================")
