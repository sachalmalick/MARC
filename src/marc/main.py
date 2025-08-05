from marc.orchestrator import Orchestrator

description = "The object is a rectangular prism with a curved top and a flat bottom. The top surface is slightly tilted, and the bottom surface is flat."

print("creating orchestrator")
orchestrator = Orchestrator(description)
print("...done")


response = orchestrator.loop()
print(response)